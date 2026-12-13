// SPDX-License-Identifier: MIT
// Copyright (c) 2026 savzbuilds contributors
// hipfire — see LICENSE and NOTICE in the project root. This module sits
// alongside hipfire's original TP collective paths (multi_gpu peer/rooted/
// direct routes; see PRIOR-ART.md) and adds an opt-in backend implemented
// by the external MIT-licensed gfx12-comm crate (savzbuilds).

//! Optional atomic-free SPSC TP backend (gfx12-comm).
//!
//! Selected by `HIPFIRE_TP_BACKEND=gfx12-spsc`. When selected (and the
//! `gfx12-comm` cargo feature is enabled), `Gpus::all_reduce_sum_f32_peer`
//! phase-1 copies (peer to local scratch) run through gfx12-comm's
//! `PinnedGttSpscTransport` exchange mode: each rank publishes its partial
//! into its own coherent-GTT mailbox slot and polls the peer epoch flag —
//! plain stores + system fences, zero cross-PCIe atomic RMWs, so the path
//! does not depend on PCIe AtomicOps (unavailable when a GPU sits behind a
//! chipset switch, the consumer dual-Radeon case). Phase-2 local adds are
//! hipfire's own, unchanged; arithmetic order matches the peer path
//! (rank0 partial in place, rank1 scratch added), so results stay
//! bit-identical to the route it replaces.
//!
//! Admission: homogeneous gfx1200 or gfx1201 pairs only (the whole-token
//! graph topologies in multi_gpu remain gfx1100/gfx1201-gated; this backend
//! is stream-based, not graph-captured, and does not claim that admission).
//! Any failure (feature off, arch not admitted, code object missing,
//! transport error) returns Err and the caller falls through to the
//! existing peer route — selection is strictly opt-in.

use hip_bridge::{DeviceBuffer, HipError, HipResult};
#[cfg(feature = "gfx12-comm")]
use rdna_compute::{DType, GpuTensor};

use crate::multi_gpu::Gpus;

/// Developer knob selecting the TP collective backend.
pub const TP_BACKEND_ENV: &str = "HIPFIRE_TP_BACKEND";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpBackendChoice {
    /// Existing routes (RCCL / peer / rooted / direct), per call site.
    Default,
    /// gfx12-comm atomic-free SPSC exchange for the peer-copy phase.
    Gfx12Spsc,
}

/// Parse `HIPFIRE_TP_BACKEND`: `gfx12-spsc` selects the SPSC backend;
/// unset, empty, or anything else keeps the existing routes.
pub fn parse_tp_backend(raw: Option<&str>) -> TpBackendChoice {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("gfx12-spsc") => TpBackendChoice::Gfx12Spsc,
        _ => TpBackendChoice::Default,
    }
}

/// True when the operator selected the gfx12-spsc TP backend.
pub fn gfx12_spsc_selected() -> bool {
    parse_tp_backend(crate::config::get().tp_backend.as_deref()) == TpBackendChoice::Gfx12Spsc
}

/// Homogeneous gfx1200 or gfx1201 pair admission for the gfx12-spsc route.
#[cfg(any(feature = "gfx12-comm", test))]
fn pair_admitted_gfx12(is_gfx1200: [bool; 2], is_gfx1201: [bool; 2]) -> bool {
    (is_gfx1200[0] && is_gfx1200[1]) || (is_gfx1201[0] && is_gfx1201[1])
}

/// Lazily-created SPSC session (mailbox pre-allocated at max payload;
/// recreated when a larger reduction arrives).
#[derive(Default)]
#[allow(dead_code)] // max_payload/transport read only under the feature
pub struct Gfx12Session {
    pub(crate) max_payload: usize,
    #[cfg(feature = "gfx12-comm")]
    transport: Option<gfx12_comm::PinnedGttSpscTransport>,
}

#[cfg(feature = "gfx12-comm")]
fn wrap_vram(buf: &DeviceBuffer, device_id: i32) -> gfx12_hip::DeviceBuf<u8, gfx12_hip::Vram> {
    // SAFETY: caller guarantees buf is a live device allocation of
    // buf.size() bytes on device_id, outliving the exchange call.
    unsafe { gfx12_hip::DeviceBuf::from_raw_parts(buf.as_ptr() as *mut u8, buf.size(), device_id) }
}

impl Gpus {
    /// All-reduce-sum of f32 buffers via the gfx12-comm SPSC exchange
    /// (TP=2, homogeneous gfx1200/gfx1201 pairs). Semantics match
    /// `all_reduce_sum_f32_peer` (in-place, rank-ordered adds); only the
    /// phase-1 peer copy transport differs. Returns Err on any
    /// unavailability so callers can fall through to the peer route.
    pub fn all_reduce_sum_f32_gfx12(
        &mut self,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        #[cfg(not(feature = "gfx12-comm"))]
        {
            let _ = (buffers, count);
            Err(HipError::new(
                0,
                "gfx12-spsc TP backend selected but hipfire-runtime was built \
                 without the gfx12-comm cargo feature",
            ))
        }
        #[cfg(feature = "gfx12-comm")]
        {
            self.all_reduce_sum_f32_gfx12_impl(buffers, count)
        }
    }

    /// Dispatch TP=2 fused residual+all-reduce sum (`residuals[r] += partials[0] + partials[1]`)
    /// using gfx12-comm SPSC mailboxes over pinned GTT.
    pub fn all_reduce_sum_f32_add_gfx12(
        &mut self,
        partials: &[&DeviceBuffer],
        residuals: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        #[cfg(not(feature = "gfx12-comm"))]
        {
            let _ = (partials, residuals, count);
            Err(HipError::new(
                0,
                "gfx12-spsc TP backend selected but hipfire-runtime was built \
                 without the gfx12-comm cargo feature",
            ))
        }
        #[cfg(feature = "gfx12-comm")]
        {
            self.all_reduce_sum_f32_add_gfx12_impl(partials, residuals, count)
        }
    }

    #[cfg(feature = "gfx12-comm")]
    fn resolve_gfx12_spsc_co() -> HipResult<std::path::PathBuf> {
        use std::path::PathBuf;
        const EMBEDDED_SPSC_HSACO: &[u8] =
            include_bytes!("../../../kernels/spsc_mailbox_gfx1200.hsaco");

        if let Ok(env_path) = std::env::var("HIPFIRE_GFX12_SPSC_CO") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.exists() {
                    return Ok(p);
                }
                return Err(HipError::new(
                    0,
                    &format!("gfx12-spsc: HIPFIRE_GFX12_SPSC_CO={trimmed} not found"),
                ));
            }
        }
        for candidate in [
            "artifacts/gfx1200/spsc_mailbox.hsaco",
            "/opt/hipfire/spsc_mailbox.hsaco",
        ] {
            let p = PathBuf::from(candidate);
            if p.exists() {
                return Ok(p);
            }
        }
        let target = std::env::temp_dir().join("hipfire-spsc_mailbox-v2.hsaco");
        let needs_write = std::fs::metadata(&target)
            .map(|m| m.len() != EMBEDDED_SPSC_HSACO.len() as u64)
            .unwrap_or(true);
        if needs_write {
            let tmp = std::env::temp_dir().join(format!(
                "hipfire-spsc_mailbox-v2.{}.tmp",
                std::process::id()
            ));
            std::fs::write(&tmp, EMBEDDED_SPSC_HSACO).map_err(|e| {
                HipError::new(
                    0,
                    &format!("gfx12-spsc: failed to stage embedded hsaco: {e}"),
                )
            })?;
            std::fs::rename(&tmp, &target).map_err(|e| {
                HipError::new(
                    0,
                    &format!("gfx12-spsc: failed to rename staged hsaco: {e}"),
                )
            })?;
        }
        Ok(target)
    }

    #[cfg(feature = "gfx12-comm")]
    fn make_gfx12_session(max_payload: usize) -> HipResult<Gfx12Session> {
        let co = Self::resolve_gfx12_spsc_co()?;
        let rt = gfx12_hip::HipRuntime::load()
            .map_err(|e| HipError::new(0, &format!("gfx12-spsc: HIP load failed: {e}")))?;
        let transport = gfx12_comm::PinnedGttSpscTransport::new(rt, &co, max_payload)
            .map_err(|e| HipError::new(0, &format!("gfx12-spsc: session init failed: {e}")))?;
        Ok(Gfx12Session {
            max_payload,
            transport: Some(transport),
        })
    }

    #[cfg(feature = "gfx12-comm")]
    fn ensure_gfx12_session_and_streams(
        &mut self,
        fn_name: &str,
        len_ok: bool,
        count: usize,
    ) -> HipResult<([i32; 2], [*mut std::ffi::c_void; 2])> {
        let n = self.devices.len();
        if !len_ok {
            return Err(HipError::new(
                0,
                &format!("{fn_name}: buffer count mismatch for n_devices={n}"),
            ));
        }
        if n != 2 {
            return Err(HipError::new(
                0,
                &format!("{fn_name}: TP=2 only (n_devices={n})"),
            ));
        }
        let admitted = pair_admitted_gfx12(
            [
                self.devices[0].arch_caps.is_gfx1200(),
                self.devices[1].arch_caps.is_gfx1200(),
            ],
            [
                self.devices[0].arch_caps.is_gfx1201(),
                self.devices[1].arch_caps.is_gfx1201(),
            ],
        );
        if !admitted {
            return Err(HipError::new(
                0,
                &format!("{fn_name}: homogeneous gfx1200/gfx1201 pair required"),
            ));
        }
        let device_ids = [self.devices[0].device_id, self.devices[1].device_id];
        let mut stream_ptrs = [std::ptr::null_mut(); 2];
        for r in 0..2 {
            let stream = self.devices[r].active_stream.as_ref().ok_or_else(|| {
                HipError::new(
                    0,
                    &format!(
                        "{fn_name}: device {r} has no active_stream — \
                         set gpus.devices[r].active_stream before calling."
                    ),
                )
            })?;
            stream_ptrs[r] = stream.raw_ptr();
        }
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| HipError::new(0, &format!("{fn_name}: count overflow")))?;
        let need_session = self
            .gfx12_tp_session
            .as_ref()
            .map_or(true, |s| s.max_payload < bytes);
        if need_session {
            self.gfx12_tp_session = Some(Self::make_gfx12_session(bytes)?);
        }
        Ok((device_ids, stream_ptrs))
    }

    #[cfg(feature = "gfx12-comm")]
    fn all_reduce_sum_f32_gfx12_impl(
        &mut self,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        use gfx12_comm::CollectiveTransport as _;

        let (device_ids, stream_ptrs) = self.ensure_gfx12_session_and_streams(
            "all_reduce_sum_f32_gfx12",
            buffers.len() == self.devices.len(),
            count,
        )?;
        let session = self
            .gfx12_tp_session
            .as_mut()
            .expect("session ensured above");
        let transport = session.transport.as_ref().ok_or_else(|| {
            HipError::new(0, "all_reduce_sum_f32_gfx12: session missing transport")
        })?;
        let mut buf0 = wrap_vram(buffers[0], device_ids[0]);
        let mut buf1 = wrap_vram(buffers[1], device_ids[1]);
        // SAFETY: stream_ptrs are live hipfire active streams,
        // borrowed for the duration of the collective enqueue.
        let st0 = unsafe { gfx12_hip::HipStream::from_raw(stream_ptrs[0]) };
        let st1 = unsafe { gfx12_hip::HipStream::from_raw(stream_ptrs[1]) };
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            eprintln!(
                "[gfx12-spsc] active on all_reduce_sum_f32_gfx12 (count={count}, devices={device_ids:?})"
            );
        });
        transport
            .all_reduce_pair(
                &mut buf0,
                &mut buf1,
                count,
                gfx12_comm::CommDType::F32,
                [&st0, &st1],
            )
            .map_err(|e| HipError::new(0, &format!("gfx12-spsc all_reduce_pair: {e}")))
    }

    #[cfg(feature = "gfx12-comm")]
    fn all_reduce_sum_f32_add_gfx12_impl(
        &mut self,
        partials: &[&DeviceBuffer],
        residuals: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        let (device_ids, stream_ptrs) = self.ensure_gfx12_session_and_streams(
            "all_reduce_sum_f32_add_gfx12",
            partials.len() == self.devices.len() && residuals.len() == self.devices.len(),
            count,
        )?;
        let session = self
            .gfx12_tp_session
            .as_mut()
            .expect("session ensured above");
        let transport = session.transport.as_ref().ok_or_else(|| {
            HipError::new(0, "all_reduce_sum_f32_add_gfx12: session missing transport")
        })?;
        let part0 = wrap_vram(partials[0], device_ids[0]);
        let part1 = wrap_vram(partials[1], device_ids[1]);
        let mut out0 = wrap_vram(residuals[0], device_ids[0]);
        let mut out1 = wrap_vram(residuals[1], device_ids[1]);
        // SAFETY: stream_ptrs are live hipfire active streams,
        // borrowed for the duration of the collective enqueue.
        let st0 = unsafe { gfx12_hip::HipStream::from_raw(stream_ptrs[0]) };
        let st1 = unsafe { gfx12_hip::HipStream::from_raw(stream_ptrs[1]) };
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            eprintln!(
                "[gfx12-spsc] active on all_reduce_sum_f32_add_gfx12 (count={count}, devices={device_ids:?})"
            );
        });
        transport
            .all_reduce_add_from_partials(
                &part0,
                &part1,
                &mut out0,
                &mut out1,
                count,
                gfx12_comm::CommDType::F32,
                [&st0, &st1],
            )
            .map_err(|e| HipError::new(0, &format!("gfx12-spsc all_reduce_add_from_partials: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tp_backend_values() {
        assert_eq!(parse_tp_backend(None), TpBackendChoice::Default);
        assert_eq!(parse_tp_backend(Some("")), TpBackendChoice::Default);
        assert_eq!(parse_tp_backend(Some("rccl")), TpBackendChoice::Default);
        assert_eq!(parse_tp_backend(Some("peer")), TpBackendChoice::Default);
        assert_eq!(parse_tp_backend(Some("bogus")), TpBackendChoice::Default);
        assert_eq!(
            parse_tp_backend(Some("gfx12-spsc")),
            TpBackendChoice::Gfx12Spsc
        );
        assert_eq!(
            parse_tp_backend(Some("  GFX12-SPSC ")),
            TpBackendChoice::Gfx12Spsc
        );
    }

    #[test]
    fn pair_admission_homogeneous_only() {
        assert!(pair_admitted_gfx12([true, true], [false, false]));
        assert!(pair_admitted_gfx12([false, false], [true, true]));
        assert!(!pair_admitted_gfx12([true, false], [false, true]));
        assert!(!pair_admitted_gfx12([false, false], [false, false]));
    }
}
