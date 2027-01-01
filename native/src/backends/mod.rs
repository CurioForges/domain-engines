//! Six-backend adapter module: a unified execution-control interface plus one
//! implementation directory per native backend.
//!
//! The shared control contract lives in [`interface`]. Each backend directory
//! owns its native bridge and its placement/sharding translation; its native
//! parameter structures stay there and are not flattened into a union type.

pub mod audio;
pub mod diffusion;
pub mod interface;
pub mod llama;
pub mod onnx;
pub mod plan;
pub mod vision;
pub mod whisper;

pub use interface::{
    BackendCapabilities, BackendControl, BackendController, BackendDescriptor, BackendId,
    ComputeUnitSpec, ControlError, DeviceMemory, DeviceRef, ExecutionSession, InferenceEvent,
    ModelPlan, Placement, ShardCapabilities, ShardMode, ShardPlan, StepOutput, StepSpec, UnitState,
    BACKEND_ABI_VERSION, CONTROL_INTERFACE_VERSION,
};
pub use plan::{discover_model_plan, load_model_plan_manifest, ModelDiscoveryRequest};

pub(crate) fn adapter(id: BackendId) -> &'static dyn BackendControl {
    match id {
        BackendId::Llama => &llama::ADAPTER,
        BackendId::Diffusion => &diffusion::ADAPTER,
        BackendId::Audio => &audio::ADAPTER,
        BackendId::Whisper => &whisper::ADAPTER,
        BackendId::Vision => &vision::ADAPTER,
        BackendId::Onnx => &onnx::ADAPTER,
    }
}
