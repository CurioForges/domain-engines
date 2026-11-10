"""Map an engine-owned settings snapshot into one worker's environment."""
from pathlib import Path


def worker_environment(settings, inherited, root):
    if not isinstance(settings, dict):
        raise TypeError('引擎运行设置必须是对象')
    values = {}
    for key in ('huggingface_token', 'models_dir', 'ollama_token'):
        value = settings.get(key, '')
        if not isinstance(value, str) or '\0' in value:
            raise ValueError(f'引擎设置 {key} 必须是不含 NUL 的文本')
        values[key] = value.strip()
    token = (values['huggingface_token'] or inherited.get('HUGGINGFACE_TOKEN', '').strip()
             or inherited.get('HF_TOKEN', '').strip())
    if '\n' in token or '\r' in token:
        raise ValueError('Hugging Face Token 必须是单行文本')
    result = {}
    if token:
        # HF_TOKEN serves Hub/Transformers; legacy pyannote paths read the other alias.
        result.update(HUGGINGFACE_TOKEN=token, HF_TOKEN=token)
    ollama_token = values['ollama_token'] or inherited.get('OLLAMA_API_KEY', '').strip()
    if '\n' in ollama_token or '\r' in ollama_token:
        raise ValueError('Ollama Token 必须是单行文本')
    if ollama_token:
        # The pinned Ollama SDK reads this when constructing every Client,
        # covering list/chat/embed/generate/ps with the same Bearer credential.
        result['OLLAMA_API_KEY'] = ollama_token
    directory = values['models_dir'] or inherited.get('GCP_MODELS_DIR', '').strip() or 'models'
    directory = Path(directory).expanduser()
    if not directory.is_absolute():
        directory = Path(root) / directory
    directory = directory.resolve()
    result['GCP_MODELS_DIR'] = str(directory)
    # Hub/Transformers capture these paths during import. Set them in the
    # child's launch environment, before discovery can import model libraries.
    # Match BaseModel's existing hf_cache layout to reuse downloaded weights.
    hf = directory / 'hf_cache'
    for name in ('HF_HOME', 'HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE',
                 'PYANNOTE_CACHE'):
        result[name] = str(hf)
    result.update(HF_ASSETS_CACHE=str(hf / 'assets'), HF_XET_CACHE=str(hf / 'xet'),
                  HF_MODULES_CACHE=str(hf / 'modules'),
                  TORCH_HOME=str(directory / 'torch_cache'),
                  NEMO_CACHE_DIR=str(directory / 'nemo_cache'),
                  MODELSCOPE_CACHE=str(directory / 'modelscope' / 'hub'),
                  PADDLE_PDX_CACHE_HOME=str(directory / 'paddlex'))
    return result


def initialize_model_libraries():
    """Configure SDK settings without environment equivalents, inside workers only."""
    import importlib.util
    import os
    if importlib.util.find_spec('modelscope') is None:
        return
    from modelscope.hub.api import ModelScopeConfig
    directory = Path(os.environ.get('GCP_MODELS_DIR', '').strip() or (Path(os.environ.get('ATELIER_ROOT', '') or Path.cwd()) / 'models')).resolve()
    os.environ['MODELSCOPE_CACHE'] = str(directory / 'modelscope' / 'hub')
    # This SDK version hardcodes Path.home() in its class default. The mutable
    # SDK setting must be assigned before any session/cookie/token operation.
    ModelScopeConfig.path_credential = str(directory / 'modelscope' / 'credentials')
