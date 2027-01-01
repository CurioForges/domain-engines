//! Six-backend adapter module: a unified execution-control interface plus one
//! implementation directory per native backend.
//!
//! The shared control contract lives in [`interface`]. Each backend directory
//! owns its native bridge and its placement/sharding translation; its native
//! parameter structures stay there and are not flattened into a union type.

pub mod interface;
pub mod plan;

macro_rules! register_backends {
    ($( $id:ident => $module:ident, $label:literal, $library:literal, [$($alias:literal),*]; )*) => {
        $(pub mod $module;)*

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum BackendId { $($id),* }

        impl BackendId {
            pub const ALL: &'static [Self] = &[$(Self::$id),*];

            pub const fn module_dir(self) -> &'static str {
                match self { $(Self::$id => stringify!($module)),* }
            }

            pub const fn label(self) -> &'static str {
                match self { $(Self::$id => $label),* }
            }

            pub const fn library(self) -> &'static str {
                match self { $(Self::$id => $library),* }
            }

            pub fn parse(value: &str) -> Option<Self> {
                match value.trim().to_ascii_lowercase().as_str() {
                    $($label $(| $alias)* => Some(Self::$id),)*
                    _ => None,
                }
            }
        }

        pub(crate) fn adapter(id: BackendId) -> &'static dyn BackendControl {
            match id { $(BackendId::$id => &$module::ADAPTER),* }
        }
    };
}

register_backends! {
    Llama => llama, "llama.cpp", "atelier_backend_llama.dll", ["llama", "llama-cpp"];
    Diffusion => diffusion, "stable-diffusion.cpp", "atelier_backend_stable_diffusion.dll",
        ["diffusion", "stable-diffusion", "stable-diffusion-cpp", "stable_diffusion"];
    Audio => audio, "audio.cpp", "atelier_backend_audio.dll", ["audio", "audio-cpp"];
    Whisper => whisper, "whisper.cpp", "atelier_backend_whisper.dll", ["whisper", "whisper-cpp"];
    Vision => vision, "vision.cpp", "atelier_backend_vision.dll", ["vision", "vision-cpp"];
    Onnx => onnx, "onnxruntime", "atelier_backend_onnx.dll", ["onnx", "onnx-runtime", "onnx runtime"];
}

pub use interface::{
    BackendCapabilities, BackendControl, BackendController, BackendDescriptor, ComputeUnitSpec,
    ControlError, DeviceMemory, DeviceRef, ExecutionSession, InferenceCapabilities, InferenceEvent,
    ModelPlan, Placement, PlacementPolicy, ShardCapabilities, ShardMode, ShardPlan, StepOutput,
    StepSpec, UnitState, BACKEND_ABI_VERSION, CONTROL_INTERFACE_VERSION,
};
pub use plan::{discover_model_plan, load_model_plan_manifest, ModelDiscoveryRequest};
