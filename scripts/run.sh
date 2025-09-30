for i in `seq 0 7` ; do python story_structure_searcher.py \
    --experiment_to_run search \
    --model_name /data/user_data/ayudhs/textarena/verifiers/outputs/textarena_checkpoint-200_TruthAndDeception-v0_2025-04-06_01-44-43/checkpoint-100 \
    --model_access_method vllm-api \
    --a_star_neighbor_priority weight-goal4 \
    --model_generated_contexts_file "/data/user_data/ayudhs/textarena/ExploreToM/logs/model_generated_contexts_checkpoint-100_n_100_p_6_m_6_r_2_update_object_state_equiv_class_for_v1_dsl_wo_upsampling.jsonl" \
    --i $i & done