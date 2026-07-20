from llmcompress.architectures import TensorRole, classify_tensor_role


def test_tensor_role_classification_common_names():
    assert classify_tensor_role("model.embed_tokens.weight") is TensorRole.EMBEDDING
    assert classify_tensor_role("layers.0.self_attn.q_proj.weight") is TensorRole.ATTENTION
    assert classify_tensor_role("layers.0.mlp.down_proj.weight") is TensorRole.FFN
    assert classify_tensor_role("router.weight") is TensorRole.ROUTER
    assert classify_tensor_role("experts.0.w1.weight") is TensorRole.EXPERT
