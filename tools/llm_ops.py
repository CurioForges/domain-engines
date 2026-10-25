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
