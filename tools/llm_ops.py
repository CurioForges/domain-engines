"""本域云端术语能力，配置与凭据不跨域传出。"""
def language_name(code):
    from domains.engines.llm.translation import TranslationEngine
    return TranslationEngine.lang_name(code)


def translate_terms(items, target_language, settings):
    from domains.engines.llm.cloud_term_translator import CloudTermTranslator
    engine = CloudTermTranslator(settings.get('term_cloud_base_url',''), settings.get('term_cloud_model',''),
        settings.get('term_cloud_api_key',''), settings.get('term_cloud_temperature',0))
    if not engine.enabled:
        raise RuntimeError('云端术语引擎未配置完整')
    return engine.translate_terms(items,target_language=target_language)


def probe_llm(host, model, token='', capability='chat', mode='inference'):
    """Probe an explicit draft; return bounded diagnostics without upstream text/secrets."""
    import time
    from domains.engines.config.llm_probe import validate_probe
    from domains.engines.llm.client import LLMClient
    params = validate_probe(dict(host=host, model=model, token=token, capability=capability, mode=mode))
    started = time.monotonic()
    result = {'ok': False, 'model': model, 'capability': capability, 'mode': mode,
              'inference_tested': False, 'protocol': None}
    client = None
    try:
        client = LLMClient(params['host'], token=params['token'], timeout=15, max_retries=0)
        result.update(protocol=client.protocol, endpoint=client.base_url)
        if mode == 'models':
            models = client.list_models()
            result.update(ok=True, model_listed=model in models or model + ':latest' in models,
                          model_count=len(models))
        else:
            result['inference_tested'] = True
            if capability == 'embedding':
                embeddings = client.embed(model, ['test'])
                if not embeddings or not embeddings[0]:
                    raise ValueError('Empty embedding response')
                result['embedding_dimensions'] = len(embeddings[0])
            else:
                client.chat(model, [{'role': 'user', 'content': 'Reply OK.'}],
                            options={'num_predict': 16}, think=False)
            result['ok'] = True
    except Exception as error:
        import httpx
        status = getattr(error, 'status_code', None)
        if status is None and getattr(error, 'response', None) is not None:
            status = error.response.status_code
        if status in (401, 403): code, message = 'authentication_failed', '鉴权失败，请检查本次输入的 Token 和访问权限'
        elif status == 404: code, message = 'not_found', '接口或模型不存在，请检查地址、模型名与服务端路由'
        elif status == 429: code, message = 'rate_limited', '服务限流或配额不足'
        elif isinstance(error, httpx.TimeoutException) or 'Timeout' in type(error).__name__: code, message = 'timeout', 'LLM 服务请求超时'
        elif isinstance(error, httpx.ConnectError) or 'Connection' in type(error).__name__: code, message = 'connection_failed', '无法连接 LLM 服务，请检查地址与网络'
        elif isinstance(error, ValueError): code, message = 'invalid_configuration_or_response', '地址配置或服务返回格式无效'
        else: code, message = 'upstream_error', 'LLM 服务拒绝请求或返回异常，请检查服务端状态'
        # Never copy exception bodies: upstream services may echo Authorization.
        result['error'] = {'code': code, 'message': message}
        if isinstance(status, int): result['error']['http_status'] = status
    finally:
        if client is not None:
            if mode == 'inference': client.close(model)
            else: client.disconnect()
        result['elapsed_ms'] = round((time.monotonic() - started) * 1000)
    return result
