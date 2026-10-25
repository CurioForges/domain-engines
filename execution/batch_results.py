"""可选逐项收集结果；模型加载和进程级失败仍由原进程池显式抛出。"""
def collect_inference(engine, item):
    try:
        return {'ok':True,'data':engine.infer(**item)}
    except Exception as exc:
        return {'ok':False,'error':str(exc)}
