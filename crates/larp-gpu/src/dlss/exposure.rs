//! The title's automatic exposure as a DLSS `ExposureTexture`: a 1x1
//! R32_FLOAT texture of ours, rewritten before each upscaler evaluate from
//! the luminance the title's own exposure metering target holds.
//!
//! The title hands its FidelityFX upscaler no exposure texture and asks for
//! auto exposure (`FFX_UPSCALE_ENABLE_AUTO_EXPOSURE`), so NGX features are
//! normally created with AutoExposure and no ExposureTexture. OptiScaler's
//! neural rendering plugin (dlssnr-amd) then has no game exposure to read
//! and falls back to metering the picture itself. The title's own metering
//! still runs: its two 1x1 RGBA32F ping-pong targets hold the scene's
//! average luminance and log2(luminance) (`crate::copyback::buffers`
//! keeps the last value the title mapped). The DLSS contract takes an
//! exposure that, multiplied into the input colour, brings mid-grey near
//! 0.2: `ExposureValue = 0.18 / (AverageLuma * 0.82)`.
//!
//! The texture is updated in the title's list before `EvaluateFeature`
//! records the feature's work, and left in NON_PIXEL_SHADER_RESOURCE, the
//! DLSS input state.

use std::ffi::c_void;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

/// State the input contract and each consumer leave the exposure texture in.
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
/// Upload slots: one dispatch uses one, a ring so a rewrite never races a
/// copy still in flight from an earlier frame.
const SLOTS: usize = 64;
/// Row pitch of a 1x1 float texture copy.
const ROW: usize = 256;

struct Ours {
    texture: ID3D12Resource,
    upload: ID3D12Resource,
    upload_data: *mut u8,
    next: usize,
}

// SAFETY: the resources are D3D12 interfaces used under the mutex; the raw
// pointer is the persistent mapping of the upload buffer.
unsafe impl Send for Ours {}

static OURS: Mutex<Option<Ours>> = Mutex::new(None);

/// The DLSS exposure value for the title's metered average luminance.
pub(crate) fn value(luma: f32) -> f32 {
    (0.18 / (luma * 0.82)).clamp(1.0 / 1024.0, 1.0e6)
}

fn make() -> Option<Ours> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 1,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a tiny committed texture.
    if let Err(e) = unsafe {
        host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut texture)
    } {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(error = %e, "DLSS: the game exposure texture could not be made (said once)");
        }
        return None;
    }
    let texture = texture?;
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &texture);
    let (upload, upload_data) = host.upload_buffer(crate::hostmem::Pool::Upload, (SLOTS * ROW) as u64)?;
    Some(Ours { texture, upload, upload_data, next: 0 })
}

/// Writes `exposure` into our 1x1 exposure texture on `list`'s command list
/// and returns its resource pointer for the NGX parameter map, or `None`
/// where the texture could not be made.
pub(crate) fn update(list: &crate::host::HostList, exposure: f32) -> Option<*mut c_void> {
    let mut guard = OURS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = make();
    }
    let ours = guard.as_mut()?;
    let index = ours.next;
    ours.next = (index + 1) % SLOTS;
    // SAFETY: inside the persistently mapped upload buffer.
    unsafe {
        std::ptr::write_volatile(ours.upload_data.add(index * ROW) as *mut f32, exposure);
    }
    let src = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&ours.upload) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: (index * ROW) as u64,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    Width: 1,
                    Height: 1,
                    Depth: 1,
                    RowPitch: ROW as u32,
                },
            },
        },
    };
    let dst = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&ours.texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    // SAFETY: an open list; the texture and upload buffer are ours and live
    // for the process; the barriers match the state each consumer leaves it
    // in (REST).
    unsafe {
        list.list.ResourceBarrier(&[crate::host::transition(&ours.texture, REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.list.ResourceBarrier(&[crate::host::transition(&ours.texture, D3D12_RESOURCE_STATE_COPY_DEST, REST)]);
    }
    Some(ours.texture.as_raw())
}
