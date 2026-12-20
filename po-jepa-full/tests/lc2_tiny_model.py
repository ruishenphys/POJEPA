"""LC2-fix4 test helper (not a test module): a tiny registered-context (32 frames, time input off) P2 model at the real
feature width 1408, built like test_ctx_scene_context.make_ctx. Import it only after po_jepa.datasets is set up (the
scoring process imports it after load_predictor restored the job environment)."""


def tiny_ctx32_model():
    import test_ctx_scene_context as tcs
    old = tcs.E
    tcs.E = 1408
    try:
        return tcs.make_ctx(32, "off").eval()
    finally:
        tcs.E = old
