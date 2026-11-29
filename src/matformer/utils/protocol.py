"""Settings a fine-tune takes from its own config rather than from the pretrained checkpoint."""


def protocol_overrides(cfg) -> dict:
    """Training/evaluation settings a fine-tune takes from its own config (not the checkpoint)."""
    keys = ("selection_metric", "testing_sample_num", "length_penalty_alpha", "decode_max_len",
            "test_attributions", "moe_aux_loss_weight", "val_greedy_top1",
            "val_greedy_max_samples")
    return {k: cfg.model[k] for k in keys if k in cfg.model}
