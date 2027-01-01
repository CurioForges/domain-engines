//! Model assets and resource ownership for an isolated native host.

use crate::backends::interface::{PreparedPlan, RunControl};
use crate::backends::{
    BackendController, BackendId, ControlError, DeviceMemory, DeviceRef, ExecutionSession,
    InferenceEvent, ModelPlan, Placement, StepOutput, UnitState,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

/// Business boundaries for future registration. The local host calls native
/// parameters directly and does not implement a media transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Processor {
    Text,
    Audio,
    Image,
    Video,
    OmnimodalEmbedding,
    OmnimodalLanguage,
    NativeInference,
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Delivery {
    #[default]
    Single,
    Stream,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelAsset {
    pub plan: ModelPlan,
    pub processors: Vec<Processor>,
    /// Units retained across invocations when the caller holds a session.
    #[serde(default)]
    pub retain_units: HashSet<String>,
    /// Choose the visible CUDA device with most free memory at unit load.
    /// Explicit placement, including sharding, lives in the compute unit.
    #[serde(default)]
    pub auto_cuda_units: HashSet<String>,
    /// Asset-supplied documentation for native invocation parameters by step.
    #[serde(default)]
    pub model_params_schema: HashMap<String, Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Invocation {
    #[serde(default)]
    pub delivery: Delivery,
    /// Native inputs by plan step. Missing inputs use the plan defaults or bindings.
    #[serde(default)]
    pub model_params: HashMap<String, Value>,
}

#[derive(Debug, Clone, Default)]
pub struct StopToken(Arc<AtomicBool>);

impl StopToken {
    pub fn stop(&self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(Debug)]
pub enum Event<'a> {
    Loaded(&'a str),
    Unloaded(&'a str),
    Inference {
        step: &'a str,
        event: InferenceEvent<'a>,
    },
}

#[derive(Serialize)]
pub struct Hardware {
    pub host: Option<DeviceMemory>,
    pub native_devices: Option<Vec<DeviceMemory>>,
}

struct Asset {
    plan: PreparedPlan,
    processors: Vec<Processor>,
    retain_units: HashSet<String>,
    auto_cuda_units: HashSet<String>,
    model_params_schema: HashMap<String, Value>,
}

pub struct Engine {
    controller: BackendController,
    assets: HashMap<String, Arc<Asset>>,
}

impl Engine {
    pub fn new(controller: BackendController) -> Self {
        Self {
            controller,
            assets: HashMap::new(),
        }
    }

    pub fn register(&mut self, asset: ModelAsset) -> Result<(), ControlError> {
        let id = asset.plan.model_id.clone();
        if self.assets.contains_key(&id) {
            return Err(invalid(format!("duplicate model asset: {id}")));
        }
        if asset.processors.is_empty() {
            return Err(invalid(format!(
                "model {id} must declare a processor boundary"
            )));
        }
        for unit in asset.retain_units.union(&asset.auto_cuda_units) {
            let spec = asset
                .plan
                .units
                .iter()
                .find(|spec| spec.id == *unit)
                .ok_or_else(|| ControlError::UnknownUnit { unit: unit.clone() })?;
            if asset.auto_cuda_units.contains(unit)
                && (asset.plan.backend != BackendId::Llama
                    || spec.placement != Placement::default())
            {
                return Err(invalid(format!(
                    "unit {unit}: automatic CUDA placement requires llama.cpp and empty explicit placement"
                )));
            }
        }
        for step in asset.model_params_schema.keys() {
            if !asset.plan.steps.iter().any(|spec| spec.id == *step) {
                return Err(ControlError::UnknownStep { step: step.clone() });
            }
        }
        self.assets.insert(
            id,
            Arc::new(Asset {
                plan: PreparedPlan::new(asset.plan)?,
                processors: asset.processors,
                retain_units: asset.retain_units,
                auto_cuda_units: asset.auto_cuda_units,
                model_params_schema: asset.model_params_schema,
            }),
        );
        Ok(())
    }

    pub fn describe(&self, model: &str) -> Result<Value, ControlError> {
        let asset = self.asset(model)?;
        let plan = asset.plan.model_plan();
        Ok(serde_json::json!({
            "model": model,
            "processors": asset.processors,
            "model_params_schema": asset.model_params_schema,
            "retain_units": asset.retain_units,
            "auto_cuda_units": asset.auto_cuda_units,
            "backend": self.controller.descriptor(plan.backend)?,
        }))
    }

    pub fn hardware(&self, backend: BackendId) -> Result<Hardware, ControlError> {
        Ok(Hardware {
            host: host_memory(),
            native_devices: self.controller.live_devices(backend)?,
        })
    }

    pub fn open_session(
        &self,
        model: &str,
        processor: Processor,
    ) -> Result<ModelLease, ControlError> {
        let asset = self.asset(model)?;
        if !asset.processors.contains(&processor) {
            return Err(invalid(format!(
                "model {model} does not declare processor {processor:?}"
            )));
        }
        Ok(ModelLease {
            execution: Mutex::new(self.controller.open_plan(asset.plan.clone())),
            asset: Arc::clone(asset),
            controller: self.controller.clone(),
            invalidated: AtomicBool::new(false),
        })
    }

    pub fn run(
        &self,
        model: &str,
        processor: Processor,
        invocation: &Invocation,
        stop: &StopToken,
        observe: impl FnMut(Event<'_>),
    ) -> Result<Vec<StepOutput>, ControlError> {
        let lease = self.open_session(model, processor)?;
        lease.run(invocation, stop, observe)
    }

    fn asset(&self, model: &str) -> Result<&Arc<Asset>, ControlError> {
        self.assets
            .get(model)
            .ok_or_else(|| invalid(format!("unknown model asset: {model}")))
    }
}

/// The holder owns the weights in this lease. Calls sharing a lease serialize.
/// The host supplies the identity and calls invalidate when its lifetime ends.
pub struct ModelLease {
    asset: Arc<Asset>,
    controller: BackendController,
    execution: Mutex<ExecutionSession>,
    invalidated: AtomicBool,
}

impl ModelLease {
    pub fn loaded_units(&self) -> Vec<String> {
        self.execution.lock().unwrap().loaded_units()
    }

    pub fn is_invalidated(&self) -> bool {
        self.invalidated.load(Ordering::Acquire)
    }

    /// Prevent new work, request cooperative stop of in-flight work, wait for
    /// its native call to return, and release all remaining unit handles.
    pub fn invalidate(&self) {
        self.invalidated.store(true, Ordering::Release);
        self.execution.lock().unwrap().release();
    }

    /// Observers run synchronously while the lease is owned by this invocation.
    /// Use StopToken in a callback to request cancellation without reentrancy.
    pub fn run(
        &self,
        invocation: &Invocation,
        stop: &StopToken,
        mut observe: impl FnMut(Event<'_>),
    ) -> Result<Vec<StepOutput>, ControlError> {
        let mut execution = self.execution.lock().unwrap();
        if self.invalidated.load(Ordering::Acquire) {
            return Err(ControlError::Closed);
        }
        for step in invocation.model_params.keys() {
            execution.step(step)?;
        }
        let backend = execution.model_plan().backend;
        let stream = matches!(invocation.delivery, Delivery::Stream);
        if stream
            && (execution.step_order().len() != 1
                || !self.controller.descriptor(backend)?.controlled_inference)
        {
            return Err(ControlError::UnsupportedControl {
                backend,
                control: "stream".into(),
                message: "streaming requires a single step with native chunk callbacks".into(),
            });
        }
        let order = execution.step_order().to_vec();
        let result: Result<Vec<_>, ControlError> = order
            .iter()
            .map(|step| {
                let unit = execution.step(step)?.unit.clone();
                self.check_stop(stop)?;
                if execution.unit_state(&unit)? == UnitState::Unloaded {
                    let placement = if self.asset.auto_cuda_units.contains(&unit) {
                        Some(self.choose_cuda(backend)?)
                    } else {
                        None
                    };
                    execution.load_unit_at(&unit, placement.as_ref())?;
                    notify(&mut observe, Event::Loaded(&unit))?;
                }
                self.check_stop(stop)?;
                let mut native_observer = |event: InferenceEvent<'_>| {
                    if stream || !matches!(event, InferenceEvent::Bytes(_)) {
                        observe(Event::Inference { step, event });
                    }
                };
                let mut control = RunControl {
                    cancelled: &stop.0,
                    invalidated: &self.invalidated,
                    observe: &mut native_observer,
                    panicked: AtomicBool::new(false),
                };
                let output = execution.run_step_controlled(
                    step,
                    invocation.model_params.get(step),
                    Some(&mut control),
                )?;
                self.check_stop(stop)?;
                if !self.asset.retain_units.contains(&unit) {
                    execution.unload_unit(&unit)?;
                    notify(&mut observe, Event::Unloaded(&unit))?;
                }
                Ok(output)
            })
            .collect();
        execution.reset_steps();
        if result.is_err() {
            for unit in execution.loaded_units() {
                execution.unload_unit(&unit)?;
            }
        }
        result
    }

    fn check_stop(&self, stop: &StopToken) -> Result<(), ControlError> {
        if self.invalidated.load(Ordering::Acquire) || stop.0.load(Ordering::Acquire) {
            Err(ControlError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn choose_cuda(&self, backend: BackendId) -> Result<Placement, ControlError> {
        let devices = self.controller.live_devices(backend)?.unwrap_or_default();
        let device = devices
            .iter()
            .filter_map(|device| {
                let name = device.name.to_ascii_lowercase();
                let index = name.strip_prefix("cuda")?.parse::<u32>().ok()?;
                Some((device, index))
            })
            .max_by_key(|(device, _)| device.free_bytes);
        let Some((device, index)) = device else {
            return Err(ControlError::UnsupportedControl {
                backend,
                control: "auto_cuda".into(),
                message: "no CUDA device is visible to the bridge".into(),
            });
        };
        Ok(Placement {
            devices: vec![DeviceRef::named("cuda", index, &device.name)],
            shard: None,
        })
    }
}

fn invalid(message: String) -> ControlError {
    ControlError::InvalidPlan { message }
}

fn notify(observe: &mut impl FnMut(Event<'_>), event: Event<'_>) -> Result<(), ControlError> {
    catch_unwind(AssertUnwindSafe(|| observe(event))).map_err(|_| ControlError::ObserverPanicked)
}

#[cfg(windows)]
fn host_memory() -> Option<DeviceMemory> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut memory = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    (unsafe { GlobalMemoryStatusEx(&mut memory) } != 0).then_some(DeviceMemory {
        name: "host".into(),
        free_bytes: memory.ullAvailPhys,
        total_bytes: memory.ullTotalPhys,
    })
}

#[cfg(not(windows))]
fn host_memory() -> Option<DeviceMemory> {
    None
}
