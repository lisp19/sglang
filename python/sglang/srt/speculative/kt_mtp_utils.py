import copy
import logging

from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def build_draft_server_args(server_args: ServerArgs) -> ServerArgs:
    draft_server_args = copy.deepcopy(server_args)
    if not getattr(server_args, "kt_mtp_enable", False):
        return draft_server_args

    draft_server_args.kt_weight_path = (
        draft_server_args.kt_mtp_weight_path or draft_server_args.kt_weight_path
    )
    # Qwen3.6 MTP experts are BF16 in mtp.safetensors. Draft KT must not
    # inherit the target model's GPTQ_INT4 method by default.
    draft_server_args.kt_method = draft_server_args.kt_mtp_method or "BF16"
    if draft_server_args.kt_mtp_gpu_experts_ratio is not None:
        draft_server_args.kt_gpu_experts_ratio = (
            draft_server_args.kt_mtp_gpu_experts_ratio
        )
        draft_server_args.kt_num_gpu_experts = None
    elif draft_server_args.kt_mtp_num_gpu_experts is not None:
        draft_server_args.kt_num_gpu_experts = (
            draft_server_args.kt_mtp_num_gpu_experts
        )
    if draft_server_args.kt_mtp_max_deferred_experts_per_token is not None:
        draft_server_args.kt_max_deferred_experts_per_token = (
            draft_server_args.kt_mtp_max_deferred_experts_per_token
        )
    draft_server_args.kt_enable_dynamic_expert_update = (
        draft_server_args.kt_mtp_enable_dynamic_expert_update
    )
    if draft_server_args.speculative_draft_attention_backend is None:
        draft_server_args.speculative_draft_attention_backend = "triton"
    if (
        draft_server_args.speculative_draft_attention_backend == "triton"
        and draft_server_args.kv_cache_dtype == "fp8_e4m3"
    ):
        draft_server_args.kv_cache_dtype = "auto"
    # Prefer keeping a CPU backup for draft-only weights so the MTP draft path
    # can be isolated from the target model's long-lived GPU parameters when the
    # memory saver stack is available.
    draft_server_args.enable_draft_weights_cpu_backup = True
    draft_server_args.kt_weight_prefix = "mtp.layers"
    draft_server_args.kt_num_layers_override = 1
    logger.info(
        "KT MTP draft mode enabled: weight_path=%s method=%s num_gpu_experts=%s gpu_ratio=%s prefix=%s draft_attn=%s draft_kv_cache_dtype=%s",
        draft_server_args.kt_weight_path,
        draft_server_args.kt_method,
        draft_server_args.kt_num_gpu_experts,
        draft_server_args.kt_gpu_experts_ratio,
        draft_server_args.kt_weight_prefix,
        draft_server_args.speculative_draft_attention_backend,
        draft_server_args.kv_cache_dtype,
    )
    return draft_server_args
