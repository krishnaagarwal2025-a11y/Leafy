"""Streamlit interface for Leafy. Run with streamlit run app.py."""

import csv
import hashlib
import io
import json
import os

import streamlit as st
from PIL import ImageOps

from leafy import LABELS
from leafy.consensus import MODELS
from leafy.demo import DEFAULT_CASES
from leafy.inference import Pipeline, RESULTS, cloud_opinions, overlay, read_image, reference
try:
    from leafy.v2.app_helpers import inspect_upload, load_v2_registry, predict_v2_single
    HAS_V2_HELPERS = True
except ImportError:
    HAS_V2_HELPERS = False

public_demo = globals().get("PUBLIC_DEMO", False)
st.set_page_config(page_title="Leafy · Apple leaf analysis", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1160px;padding-top:3.6rem;padding-bottom:3rem}
[data-testid="stImage"] img{border-radius:14px}
[data-testid="stVerticalBlockBorderWrapper"]{background:white}
.eyebrow{font-size:.74rem;font-weight:700;letter-spacing:.13em;color:#527164;text-transform:uppercase}
.brand{display:flex;align-items:center;gap:.7rem;font-size:1.45rem;font-weight:750;letter-spacing:-.04em}
.brand span{font-size:.91rem;color:#587265;font-weight:450;letter-spacing:0;border-left:1px solid #cad8ce;padding-left:.9rem;margin-left:.3rem}
.leaf{width:29px;height:33px;border-radius:95% 5% 90% 12%;background:linear-gradient(135deg,#6b973e 48%,#fafbf7 49%,#fafbf7 51%,#176345 52%);transform:rotate(9deg)}
.call{padding:1.25rem 1.45rem;border-radius:16px;background:#e4f1e7;margin:.2rem 0 .5rem}
.defer{background:#fff0d2}.revise{background:#e4effa}
.answer{font-size:1.9rem;letter-spacing:-.04em;font-weight:700;line-height:1.2;margin:.35rem 0 .65rem}
.row{display:grid;grid-template-columns:8.8rem 1fr 3.4rem;align-items:center;gap:.45rem;margin:.53rem 0;font-size:.86rem}
.track{background:#e8eee9;border-radius:10px;overflow:hidden;height:8px}.fill{background:#297857;height:100%;border-radius:10px}
.row b{text-align:right;font-variant-numeric:tabular-nums}
</style>
<div class="brand"><div class="leaf"></div> Leafy <span>Apple leaf analysis</span></div>
""", unsafe_allow_html=True)
st.divider()

NAMES = dict(zip(MODELS, ("EfficientNet-B0", "ResNet-18")))


def label(value):
    return value.replace("_", " ").capitalize() if value else "Human review needed"


def tag(text):
    st.markdown(f'<div class="eyebrow">{text}</div>', unsafe_allow_html=True)


def bars(values):
    html = ""
    for k in sorted(LABELS, key=values.get, reverse=True):
        v = values[k]
        html += (f'<div class="row"><span>{label(k)}</span><div class="track">'
                 f'<div class="fill" style="width:{100*v:.3f}%"></div></div><b>{v:.1%}</b></div>')
    st.markdown(html, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def pipeline():
    return Pipeline()


@st.cache_data(show_spinner=False)
def manifest():
    with (RESULTS / "data/processed/manifest.csv").open(newline="", encoding="utf-8") as file:
        return {r["path"]: r for r in csv.DictReader(file)}


@st.cache_data(show_spinner=False, max_entries=12)
def example(path):
    return reference(manifest()[path])


def png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def show_result(result, maps, image):
    d, case = result["decision"], result["evidence"]
    action = {"defer": "Deferred", "retain": "Retained", "revise": "Revised"}[d["action"]]
    st.markdown(f"""<div class="call {d['action']}"><div class="eyebrow">{action} · Local decision</div>
        <div class="answer">{label(d['final'])}</div>{result['explanation']}</div>""", unsafe_allow_html=True)
    st.caption(f"Initial answer · {label(d['initial'])}   /   Second look · {'Yes' if d['rechecked'] else 'No'}")
    top_sim = max((h["similarity"] for h in result.get("neighbors", [])), default=1.0)
    if top_sim < 0.62:
        st.warning(f"Low visual similarity to apple leaf dataset (top CLIP cosine {top_sim:.3f} < 0.620). Verify this photo shows a single apple leaf.")
    v2_models = load_v2_registry() if HAS_V2_HELPERS else []
    if v2_models:
        with st.expander("V2 Fine-Tuned Checkpoints (Calibrated + 4-View TTA)"):
            chosen_idx = st.selectbox("Select V2 checkpoint", range(len(v2_models)),
                                      format_func=lambda i: f"{v2_models[i]['name']} (val F1 {v2_models[i]['val_macro_f1']})")
            if st.button("Run V2 calibrated prediction", key="v2_run_" + str(st.session_state.photo_id)):
                v2_out = predict_v2_single(image, v2_models[chosen_idx], use_tta=True, max_clip_sim=top_sim)
                st.write(f"**{label(v2_out['predicted_label'])}** · {v2_out['confidence']:.1%} (T={v2_out['temperature']})")
                if v2_out.get("ood") and v2_out["ood"]["is_ood"]:
                    for r in v2_out["ood"]["reasons"]:
                        st.warning(r)
                bars(v2_out["probabilities"])
    scores, cam, neighbors, audit, cloud = st.tabs(["Predictions", "Grad-CAM", "Similar leaves", "Decision", "Cloud"])
    with scores:
        for i, (col, m) in enumerate(zip(st.columns(2), MODELS)):
            with col:
                record = result["models"][m]
                tag(NAMES[m])
                st.subheader(label(record["predicted_label"]))
                bars(record["probabilities"])
                st.caption(f"Validation trust for this label · {case['trust'][i]:.1%}")
        st.caption("Scores are model estimates. Trust is smoothed precision on validation photos for the predicted class.")
    with cam:
        st.write("Warm highlights show regions supporting each model’s first choice. These coarse maps do not mark disease boundaries.")
        strength = st.slider("Overlay strength", 0, 100, 65, format="%d%%")
        for col, m in zip(st.columns(2), MODELS):
            with col:
                crop, heat = maps[m]
                tag(NAMES[m])
                st.write(label(result["models"][m]["predicted_label"]))
                blended = overlay(crop, heat, strength / 100)
                st.image(blended, width="stretch")
                if not heat.any():
                    st.caption("No positive activation for this class.")
                st.download_button("Save overlay", png(blended), f"{m}-gradcam.png", "image/png", key=m)
        st.caption("Set strength to zero to see the exact center crop. Grad-CAM explains a model logit, not the final controller decision.")
    with neighbors:
        st.write("Five nearest training images · CLIP cosine similarity")
        for col, hit in zip(st.columns(5), result["neighbors"]):
            with col:
                try:
                    thumb = read_image(example(hit["path"]))
                    st.image(ImageOps.fit(thumb, (180,180)), width="stretch")
                except (OSError, ValueError):
                    st.caption("Photo unavailable")
                st.caption(f"{label(hit['label'])} · {hit['similarity']:.3f}")
        tag("Weighted neighbor support")
        bars(case["support"])
        st.caption("[AppleLeaf9](https://github.com/JasonYangCode/AppleLeaf9) · Yang, Duan and Wang · CC BY 4.0 · cropped previews")
    with audit:
        st.write(f"**Primary model** · {NAMES[result['primary']]}")
        st.write(f"**Initial agreement check** · {label(d['original_status'])}")
        if d["rechecked"]:
            st.write(f"**Second-look candidate** · {label(d['candidate'])}")
            st.write(f"**Risk** · {d['risk']:.3f}  /  validation cutoff {result['risk_threshold']:.3f}")
            for m in MODELS:
                views = case[m + "_views"]
                st.write(f"**{NAMES[m]}** · padded and mirrored views")
                bars({k: sum(v[k] for v in views)/len(views) for k in LABELS})
        st.caption("The controller combines class trust, confidence, agreement and retrieval. It can leave the final label blank for human review.")
    with cloud:
        if public_demo:
            st.info("This demo uses the two CNNs and CLIP. Photos stay on the app server during analysis.")
        elif os.getenv("LEAFY_ENABLE_CLOUD") == "1" and st.get_option("server.address") in {"127.0.0.1", "::1", "localhost"}:
            st.write("A separate comparison sends the resized photo to Google and Groq using the server’s API keys. Requests use quota and may incur charges. Use only photos you can share.")
            ok = st.checkbox("I agree to send this photo to both providers", key="consent_" + st.session_state.photo_id)
            if st.button("Request cloud opinions", disabled=not ok):
                with st.spinner("Waiting for provider replies…"):
                    st.session_state.opinions = cloud_opinions(image)
            for m, answer in st.session_state.get("opinions", {}).items():
                st.write(m)
                if "error" in answer:
                    st.warning(answer["error"])
                else:
                    st.text(f"{label(answer['predicted_label'])} · {answer['confidence']:.1%}")
                    st.text(answer["rationale"])
        else:
            st.info("Cloud comparison is disabled. For a trusted local session, see the optional setup in README.md.")
    st.download_button("Download analysis · JSON", json.dumps({**result, "cloud": st.session_state.get("opinions", {})},
                       indent=2, allow_nan=False), "leafy-analysis.json", "application/json")


left, right = st.columns([.85, 1.35], gap="large")
with left:
    tag("01  /  Leaf photo")
    mode = st.segmented_control("Source", ["Example", "Upload"], default="Example", required=True,
                                label_visibility="collapsed", width="stretch")
    raw = None
    try:
        if mode == "Upload":
            if public_demo:
                st.caption("Your photo will be processed on the Streamlit server. Use a leaf photo without personal information.")
            upload = st.file_uploader("Choose one apple leaf photo", type=["jpg","jpeg","png","webp"])
            if upload is not None:
                raw = upload.getvalue()
        else:
            selected = st.selectbox("Choose a case", range(len(DEFAULT_CASES)),
                                    format_func=lambda i: DEFAULT_CASES[i][0], label_visibility="collapsed")
            raw = example(DEFAULT_CASES[selected][1])
        image = read_image(raw) if raw else None
    except (ValueError, OSError) as error:
        st.warning(str(error) if mode == "Upload" else "Example unavailable. Check your connection or upload a photo.")
        image = None
    current = hashlib.sha256(raw).hexdigest() if image else None
    if current != st.session_state.get("photo_id"):
        st.session_state.photo_id = current
        for key in ("analysis", "opinions"):
            st.session_state.pop(key, None)
    if image:
        preview = ImageOps.contain(image, (840, 720))
        st.image(preview, width="stretch")
        st.caption(f"{image.width} × {image.height} px  ·  " + ("AppleLeaf9 test image" if mode == "Example" else "Your upload"))
        if HAS_V2_HELPERS:
            with st.expander("Image quality & leaf isolation (V2)"):
                qres = inspect_upload(image, preview_mask=True)
                qinfo = qres["quality"]
                if qinfo["ok"]:
                    st.success(f"Quality OK · sharpness {qinfo['blur_score']:.0f} · brightness {qinfo['mean_brightness']:.0f}/255")
                else:
                    for w in qinfo["warnings"]:
                        st.warning(w)
                if st.checkbox("Preview disease-aware leaf mask", value=False, key="mask_prev_" + str(st.session_state.photo_id)):
                    mc1, mc2 = st.columns(2)
                    mc1.image(ImageOps.contain(image, (360, 360)), caption="Original", width="stretch")
                    if qres["masked_preview"] is not None:
                        mm = qres["mask_meta"]
                        mc2.image(ImageOps.contain(qres["masked_preview"], (360, 360)),
                                  caption=f"Adaptive ({mm['strategy']}, {mm['fg_frac']:.0%} leaf)", width="stretch")
    start = st.button("Analyze leaf", type="primary", width="stretch", disabled=image is None)
    st.caption("The first analysis may take a few minutes while the server downloads model weights.")
with right:
    tag("02  /  Analysis")
    if start:
        with st.spinner("Loading the models and examining this leaf…"):
            try:
                st.session_state.analysis = pipeline().analyze(image)
            except Exception:
                st.error("Analysis failed. Check the model files and first-run connection. See the setup in README.md.")
    if "analysis" in st.session_state:
        show_result(*st.session_state.analysis, image)
    else:
        st.title("What does the leaf show?")
        st.write("Choose an example or upload a clear photo of a single apple leaf. Keep the leaf centered and in focus.")
        with st.container(border=True):
            tag("After analysis")
            st.markdown("**Two model predictions**  \nCompare six possible labels and their validation trust.")
            st.markdown("**Grad-CAM overlays**  \nSee which parts of the leaf influenced each model.")
            st.markdown("**Five similar leaves**  \nInspect the training examples behind the decision.")
        st.caption("Supported labels · " + " · ".join(label(k) for k in LABELS))
st.divider()
st.caption("Research prototype · Only for apple leaves. Unrelated images and unknown conditions can receive confident labels.")
with st.expander("How reliable is the local decision?"):
    metrics = json.loads((RESULTS / "artifacts/reevaluation/metrics.json").read_text())["test"]
    field = json.loads((RESULTS / "cornell/metrics.json").read_text())["review"]
    for col, name, record in zip(st.columns(2), ("AppleLeaf9 · six classes", "Cornell · three shared classes"),
                                 (metrics, field)):
        with col:
            tag(name)
            n = record["retained"] + record["revised"]
            before = 1 - record["initial_errors_on_accepted"] / n
            after = 1 - record["final_errors_on_accepted"] / n
            st.metric("Accuracy on accepted images", f"{after:.2%}", f"{(after-before)*100:+.2f} pp after review")
            st.caption(f"{n} accepted · {record['deferred']} deferred · {record['coverage']:.1%} coverage")
    st.write("Each change compares the primary prediction with the final answer on the same accepted images. "
             "Review lost more correct answers than it fixed on Cornell. Shared source material limits independence.")
