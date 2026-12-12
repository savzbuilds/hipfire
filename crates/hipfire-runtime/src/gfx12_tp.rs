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

    #[cfg(feature = "gfx12-comm")]
    fn make_gfx12_session(max_payload: usize) -> HipResult<Gfx12Session> {
        use std::path::Path;
        let co = std::env::var("HIPFIRE_GFX12_SPSC_CO")
            .unwrap_or_else(|_| "artifacts/gfx1200/spsc_mailbox.hsaco".to_string());
        if !Path::new(&co).exists() {
            return Err(HipError::new(
                0,
                &format!(
                    "gfx12-spsc: SPSC code object {co} not found — build it with \
                     scripts/build-hsaco.sh in the savz-amd-gfx1200-rust repo or \
                     set HIPFIRE_GFX12_SPSC_CO"
                ),
            ));
        }
        let rt = gfx12_hip::HipRuntime::load()
            .map_err(|e| HipError::new(0, &format!("gfx12-spsc: HIP load failed: {e}")))?;
        let transport = gfx12_comm::PinnedGttSpscTransport::new(rt, Path::new(&co), max_payload)
            .map_err(|e| HipError::new(0, &format!("gfx12-spsc: session init failed: {e}")))?;
        Ok(Gfx12Session {
            max_payload,
            transport: Some(transport),
        })
    }

    #[cfg(feature = "gfx12-comm")]
    fn all_reduce_sum_f32_gfx12_impl(
        &mut self,
        buffers: &[&DeviceBuffer],
        count: usize,
    ) -> HipResult<()> {
        use gfx12_comm::CollectiveTransport as _;

        let n = self.devices.len();
        if buffers.len() != n {
            return Err(HipError::new(
                0,
                &format!(
                    "all_reduce_sum_f32_gfx12: buffers.len()={} != n_devices={n}",
                    buffers.len()
                ),
            ));
        }
        if n != 2 {
            return Err(HipError::new(
                0,
                &format!("all_reduce_sum_f32_gfx12: TP=2 only (n_devices={n})"),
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
                "all_reduce_sum_f32_gfx12: homogeneous gfx1200/gfx1201 pair required",
            ));
        }
        let device_ids = [self.devices[0].device_id, self.devices[1].device_id];
        let mut stream_ptrs = [std::ptr::null_mut(); 2];
        for r in 0..2 {
            let stream = self.devices[r].active_stream.as_ref().ok_or_else(|| {
                HipError::new(
                    0,
                    &format!(
                        "all_reduce_sum_f32_gfx12: device {r} has no active_stream — \
                         set gpus.devices[r].active_stream before calling."
                    ),
                )
            })?;
            stream_ptrs[r] = stream.raw_ptr();
        }
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| HipError::new(0, "all_reduce_sum_f32_gfx12: count overflow"))?;
        self.ensure_peer_ar_tmp(bytes)?;

        let need_session = self
            .gfx12_tp_session
            .as_ref()
            .map_or(true, |s| s.max_payload < bytes);
        if need_session {
            self.gfx12_tp_session = Some(Self::make_gfx12_session(bytes)?);
        }

        // Phase 1: SPSC-exchange each rank's partial into the peer's
        // local scratch (same slot layout as all_reduce_sum_f32_peer).
        {
            let session = self
                .gfx12_tp_session
                .as_mut()
                .expect("session ensured above");
            let transport = session.transport.as_ref().ok_or_else(|| {
                HipError::new(0, "all_reduce_sum_f32_gfx12: session missing transport")
            })?;
            let send0 = wrap_vram(buffers[0], device_ids[0]);
            let send1 = wrap_vram(buffers[1], device_ids[1]);
            let mut recv0 = wrap_vram(&self.peer_ar_tmp[0][0], device_ids[0]);
            let mut recv1 = wrap_vram(&self.peer_ar_tmp[1][0], device_ids[1]);
            // SAFETY: stream_ptrs are live hipfire active streams,
            // borrowed for the duration of the exchange enqueue.
            let st0 = unsafe { gfx12_hip::HipStream::from_raw(stream_ptrs[0]) };
            let st1 = unsafe { gfx12_hip::HipStream::from_raw(stream_ptrs[1]) };
            transport
                .exchange_experts(
                    [&send0, &send1],
                    [&mut recv0, &mut recv1],
                    [bytes, bytes],
                    [&st0, &st1],
                )
                .map_err(|e| HipError::new(0, &format!("gfx12-spsc exchange: {e}")))?;
        }

        // Phase 2: identical local adds to all_reduce_sum_f32_peer
        // (stream-ordered behind the exchange kernels per device).
        for r in 0..2 {
            let dst = GpuTensor {
                buf: unsafe { buffers[r].alias() },
                shape: vec![count],
                dtype: DType::F32,
            };
            let src = GpuTensor {
                buf: unsafe { self.peer_ar_tmp[r][0].alias() },
                shape: vec![count],
                dtype: DType::F32,
            };
            self.devices[r].bind_thread()?;
            self.devices[r].add_inplace_f32(&dst, &src)?;
        }
        Ok(())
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
