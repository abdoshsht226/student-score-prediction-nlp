import pandas as pd
import streamlit as st

from common import MODEL_LABELS, figure, page_setup, read_csv, read_json

page_setup("Model Performance")
st.title("📊 Model Performance")

meta = read_json("final_model.json")
exp2 = read_csv("exp2_results.csv")
exp1 = read_csv("exp1_results.csv")
ev = read_json("evaluation_summary.json")
if meta is None or exp2 is None:
    st.error("No results found. Run `python -m scorepred.train` and `python -m scorepred.evaluate`.")
    st.stop()

st.subheader("Best model (selected by 5-fold cross-validation)")
m = meta["test_metrics"]
c = st.columns(5)
c[0].metric("Model", MODEL_LABELS.get(meta["selected_model"], meta["selected_model"]))
c[1].metric("MAE", f"{m['MAE']:.3f}")
c[2].metric("RMSE", f"{m['RMSE']:.3f}")
c[3].metric("R²", f"{m['R2']:.3f}")
c[4].metric("QWK", f"{m['QWK']:.3f}")
st.caption(f"Configuration: **{meta['selected_config']}** · hyper-parameters: `{meta['best_params']}` · "
           f"CV RMSE {meta['cv_rmse_mean']:.3f} ± {meta['cv_rmse_std']:.3f} · test n = {meta['n_test']}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Comparison table", "Charts", "Errors & fairness", "Generalisation",
                                        "Fine-tuned transformer (GPU)"])
with tab1:
    show = exp2.assign(model=exp2["model"].map(MODEL_LABELS))[
        ["config", "model", "cv_rmse_mean", "cv_rmse_std", "test_MAE", "test_MSE", "test_RMSE", "test_R2",
         "test_QWK"]].sort_values("cv_rmse_mean")
    st.markdown("**Experiment 2 – configurations A/B/C × models** (sorted by CV RMSE; test metrics reported only)")
    st.dataframe(show.round(4), hide_index=True, width="stretch")
    if exp1 is not None:
        st.markdown("**Experiment 1 – text representations (Ridge, text only)**")
        st.dataframe(exp1[["config", "cv_rmse_mean", "cv_rmse_std", "test_RMSE", "test_R2", "best_params"]]
                     .sort_values("cv_rmse_mean").round(4), hide_index=True, width="stretch")
    if ev:
        st.markdown("**Does NLP help? Paired bootstrap on the test set (2,000 resamples)**")
        rows = [{"comparison": k.replace("_", " "), "RMSE difference": v["rmse_diff"],
                 "95% CI": f"[{v['ci95_low']:.3f}, {v['ci95_high']:.3f}]"} for k, v in ev["bootstrap"].items()]
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
        st.caption("Negative difference = the first configuration has lower error. A CI that excludes 0 "
                   "indicates a difference unlikely to be due to the particular test sample.")
with tab2:
    figure("eval_01_model_comparison.png")
    figure("eval_02_text_representations.png")
    figure("eval_06_permutation_importance.png")
    figure("eval_07_ridge_coefficients.png")
with tab3:
    figure("eval_03_pred_vs_true.png")
    figure("eval_04_error_by_prompt.png")
    figure("eval_05_fairness.png")
    fa = read_csv("fairness_audit.csv")
    if fa is not None:
        st.dataframe(fa, hide_index=True, width="stretch")
with tab4:
    figure("eval_08_prompt_generalisation.png")
    if ev and "generalisation_gap" in ev:
        st.dataframe(pd.DataFrame(ev["generalisation_gap"]), hide_index=True, width="stretch")
with tab5:
    ft = read_json("exp4_transformer.json")
    if ft is None:
        st.info("Experiment 4 has not been run. On a CUDA GPU: `python -m scorepred.finetune`.")
    else:
        st.markdown(f"**Experiment 4 – fine-tuning `{ft['model_name']}` end-to-end** on {ft['gpu'] or ft['device']} "
                    f"({ft['train_minutes']:.0f} min). The checkpoint and the blend weight were chosen on a "
                    f"validation fold of the training set ({ft['n_val']:,} essays); the test set was used once.")
        rows = []
        for name, label in (("ridge_final", "Ridge C (deployed model)"), ("transformer", "Fine-tuned DeBERTa"),
                            ("blend", f"Blend (transformer weight {ft['blend_weight_transformer']:.2f})")):
            v, t = ft["metrics"][name]["val"], ft["metrics"][name]["test"]
            rows.append({"model": label, "val RMSE": v["RMSE"], "test MAE": t["MAE"], "test RMSE": t["RMSE"],
                         "test R²": t["R2"], "test QWK": t["QWK"]})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
        b = ft["bootstrap_test"]
        st.caption("Paired bootstrap of test RMSE differences vs Ridge: transformer "
                   f"{b['transformer_minus_ridge']['rmse_diff']:+.3f} "
                   f"[{b['transformer_minus_ridge']['ci95_low']:.3f}, {b['transformer_minus_ridge']['ci95_high']:.3f}], "
                   f"blend {b['blend_minus_ridge']['rmse_diff']:+.3f} "
                   f"[{b['blend_minus_ridge']['ci95_low']:.3f}, {b['blend_minus_ridge']['ci95_high']:.3f}].")
        figure("eval_09_transformer_finetuning.png")
        st.caption("The app's predictions use the Ridge model: it is ~1 MB, runs on any CPU and is explainable, "
                   "whereas the fine-tuned transformer is ~570 MB and needs a GPU to be practical.")
