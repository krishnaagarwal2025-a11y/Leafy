"""Streamlit interface for Leafy V2. Run with `streamlit run app.py`."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import streamlit as st
from PIL import ImageOps

from leafy import LABELS
from leafy.demo import DEFAULT_CASES
from leafy.inference import RESULTS, overlay, read_image, reference
from leafy.v2.app_helpers import inspect_upload, reference_v2
from leafy.v2.segment import HAS_CV2

public_demo = globals().get("PUBLIC_DEMO", False)
st.set_page_config(page_title="Leafy V2 · Apple leaf analysis", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1160px;padding-top:3.4rem;padding-bottom:3rem}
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
<div class="brand"><div class="leaf"></div> Leafy V2 <span>Apple leaf analysis · Kaggle T4</span></div>
""", unsafe_allow_html=True)
st.divider()

V2_KEYS = ("convnext_tiny", "efficientnet_b3")
V2_NAMES = {"convnext_tiny": "ConvNeXt-Tiny (V2)", "efficientnet_b3": "EfficientNet-B3 (V2)"}
V1_KEYS = ("efficientnet_b0", "resnet18")
V1_NAMES = {"efficientnet_b0": "EfficientNet-B0 (V1)", "resnet18": "ResNet-18 (V1)"}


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
def load_pipeline(v23=False):
    if v23 and not public_demo:
        from leafy.v2.inference23 import V23Pipeline
        return V23Pipeline(), "v2.3"
    try:
        from leafy.v2.inference_v2 import V2Pipeline
        return V2Pipeline(allow_download=True), "v2"
    except Exception as exc:
        # Clean offline fallback to V1 only if V2 assets are unreachable.
        try:
            from leafy.inference import Pipeline
            return Pipeline(), f"v1-fallback:{type(exc).__name__}"
        except Exception:
            raise exc


@st.cache_data(show_spinner=False)
def manifest():
    with (RESULTS / "data/processed/manifest.csv").open(newline="", encoding="utf-8") as file:
        return {r["path"]: r for r in csv.DictReader(file)}


@st.cache_data(show_spinner=False, max_entries=16)
def example(path):
    rec = manifest()[path]
    local_v2 = Path("data/v2/raw") / path
    if local_v2.is_file():
        return local_v2.read_bytes()
    return reference(rec)


@st.cache_data(show_spinner=False, max_entries=24)
def neighbor_thumb(hit_path, repo, source_path, source_revision, blob_sha):
    if repo == "local-field" and not public_demo:
        from leafy.v2.inference23 import field_preview
        return field_preview(hit_path, blob_sha)
    if repo and source_path and source_revision:
        return reference_v2({
            "path": hit_path,
            "repo": repo,
            "source_path": source_path,
            "source_revision": source_revision,
            "blob_sha": blob_sha,
        })
    return reference(manifest()[hit_path])


def png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def show_result(result, maps, image, pipe, mode_tag):
    is_v2 = result.get("version") == "v2"
    model_keys = V2_KEYS if is_v2 else V1_KEYS
    names = V2_NAMES if is_v2 else V1_NAMES
    d, case = result["decision"], result["evidence"]
    action = {"defer": "Deferred", "retain": "Retained", "revise": "Revised"}[d["action"]]
    ver_label = "Leafy V2" if is_v2 else "Leafy V1 (fallback)"
    if result.get("controller") == "v2.3":
        ver_label = "Leafy V2.3 preview"
        st.warning("Research preview only. This version misclassified 15 of 25 unsupported mosaic photos and made more errors on field uploads than V2.2.")
    elif result.get("controller") == "v2.1":
        ver_label = "Leafy V2.1 preview"
    st.markdown(f"""<div class="call {d['action']}"><div class="eyebrow">{action} · {ver_label}</div>
        <div class="answer">{label(d['final'])}</div>{result['explanation']}</div>""", unsafe_allow_html=True)
    tta_note = " · 4-view TTA" if result.get("tta") else " · single view" if is_v2 else ""
    st.caption(
        f"Initial answer · {label(d['initial'])}   /   Second look · {'Yes' if d['rechecked'] else 'No'}{tta_note}"
    )

    if mode_tag.startswith("v1-fallback"):
        st.info("V2 model release bundle was unreachable; running local V1 frozen fallback.")

    # Validation-calibrated OOD warning (non-blocking).
    ood = result.get("ood")
    if ood and ood.get("is_ood"):
        sev = ood.get("severity", "caution")
        msg = " **OOD / non-leaf warning:** " if sev == "high" else " **Domain-shift / framing notice:** "
        details = " ".join(ood.get("reasons", []))
        if sev == "high":
            st.error(msg + details + " Verify this photo shows a single apple leaf.")
        else:
            st.warning(
                msg + details
                + " Field/mobile apple leaves can sit below the tight AppleLeaf9 validation quantile (p02)."
            )
    elif not is_v2:
        top_sim = max((h["similarity"] for h in result.get("neighbors", [])), default=1.0)
        if top_sim < 0.62:
            st.warning(f"Low visual similarity to apple leaf dataset (top CLIP cosine {top_sim:.3f} < 0.620).")

    # Optional disease-aware masked ResNet-18 (lazy-loaded only when cv2 is installed).
    if is_v2 and HAS_CV2:
        with st.expander("Optional: Disease-aware masked ResNet-18 (V2 · 59.69% Cornell scab recall)"):
            st.caption("Uses adaptive CIELAB/GrabCut background removal before 4-view TTA inference.")
            if st.button("Run masked ResNet-18 prediction", key="v2_masked_" + str(st.session_state.photo_id)):
                with st.spinner("Loading masked ResNet-18…"):
                    m_out = pipe.predict_masked_optional(image, use_tta=bool(result.get("tta", True)))
                st.write(
                    f"**{label(m_out['predicted_label'])}** · {m_out['confidence']:.1%} "
                    f"(T={m_out['temperature']}, mask={'applied' if m_out['mask_applied'] else 'fallback'})"
                )
                bars(m_out["probabilities"])

    scores, cam, neighbors, audit, cloud = st.tabs(
        ["Predictions", "Grad-CAM", "Similar leaves", "Decision", "Cloud"]
    )
    with scores:
        for i, (col, m) in enumerate(zip(st.columns(2), model_keys)):
            with col:
                record = result["models"][m]
                tag(names[m])
                st.subheader(label(record["predicted_label"]))
                bars(record["probabilities"])
                extra = f" · T={record['temperature']}" if "temperature" in record else ""
                st.caption(f"Validation trust for this label · {case['trust'][i]:.1%}{extra}")
        st.caption(
            "Probabilities are temperature-calibrated strictly on validation logits. "
            "Trust is Laplace-smoothed validation precision for each predicted class."
        )
    with cam:
        st.write("Warm highlights show regions supporting each model’s top choice. These coarse maps do not mark exact lesion boundaries.")
        strength = st.slider("Overlay strength", 0, 100, 65, format="%d%%")
        for col, m in zip(st.columns(2), model_keys):
            with col:
                crop, heat = maps[m]
                tag(names[m])
                st.write(label(result["models"][m]["predicted_label"]))
                blended = overlay(crop, heat, strength / 100)
                st.image(blended, width="stretch")
                if not heat.any():
                    st.caption("No positive activation for this class.")
                st.download_button("Save overlay", png(blended), f"{m}-gradcam.png", "image/png", key=m)
        st.caption("Set strength to zero to see the exact padded input view.")
    with neighbors:
        count_label = "5,411 deduplicated V2" if is_v2 else "418 V1"
        if mode_tag == "v2.3":
            count_label = f"{result['index_size']:,} V2.3"
        st.write(f"Five nearest training images ({count_label} train embeddings · CLIP ViT-B/32 cosine similarity)")
        for col, hit in zip(st.columns(5), result["neighbors"]):
            with col:
                try:
                    raw_hit = neighbor_thumb(
                        hit["path"],
                        hit.get("repo", ""),
                        hit.get("source_path", ""),
                        hit.get("source_revision", ""),
                        hit.get("blob_sha", ""),
                    )
                    thumb = read_image(raw_hit)
                    st.image(ImageOps.fit(thumb, (180, 180)), width="stretch")
                except (OSError, ValueError, KeyError):
                    st.caption("Preview unavailable")
                st.caption(f"{label(hit['label'])} · {hit['similarity']:.3f}")
        if mode_tag == "v2.3":
            st.caption("Field sources include Plant Pathology 2021 and ICAR-CITH. Local field previews use SHA-256.")
        tag("Similarity-weighted neighbor support")
        bars(case["support"])
        st.caption(
            "[AppleLeaf9](https://github.com/JasonYangCode/AppleLeaf9) (CC BY 4.0) & "
            "[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) · pinned SHA-1 verified previews"
        )
    with audit:
        st.write(f"**Primary model** · {names[result['primary']]}")
        st.write(f"**Initial agreement check** · {label(d['original_status'])}")
        st.write(f"**Risk score** · {d['risk']:.4f}  /  validation cutoff {result['risk_threshold']:.4f}")
        if is_v2:
            st.write(f"**Normalized entropy** · {case['entropy_norm']:.4f}  ·  **Model JS divergence** · {case['js_div']:.4f}")
            st.write(f"**Top CLIP similarity** · {case['max_sim']:.4f}  ·  **Retrieval support (initial)** · {case['support_initial']:.1%}")
            if d.get("flag_reasons"):
                st.write("**Trigger reasons** · " + ", ".join(r.replace("_", " ") for r in d["flag_reasons"]))
            if result.get("controller") in ("v2.1", "v2.3"):
                st.write(f"**Retrieval reliability** · {case['retrieval_reliability']:.3f} "
                         f"· {case['independent_blobs']} unique images")
                if mode_tag != "v2.3":
                    st.caption(f"Original V2 action · {result['baseline_decision']['action']}")
            elif d["rechecked"]:
                st.write(f"**Second-look candidate** · {label(d['candidate'])} (margin {d['margin']:+.4f})")
        elif d["rechecked"]:
            st.write(f"**Second-look candidate** · {label(d['candidate'])}")
        if ood:
            st.caption(
                f"OOD checks · CLIP sim={ood['max_clip_similarity']:.3f} · "
                f"MSP={ood['msp']:.3f} · free energy={ood['energy']:.2f}"
            )
        st.caption("The controller combines class trust, calibrated confidence, model divergence, and CLIP retrieval support.")
    with cloud:
        if public_demo:
            st.info(
                "This public demo runs **Leafy V2** (`ConvNeXt-Tiny` + `EfficientNet-B3` + `CLIP ViT-B/32`) "
                "locally on the app server. Zero external API calls or API keys are used."
            )
        elif os.getenv("LEAFY_ENABLE_CLOUD") == "1" and st.get_option("server.address") in {"127.0.0.1", "::1", "localhost"}:
            from leafy.inference import cloud_opinions
            st.write("A separate comparison sends the resized photo to Google and Groq using the server’s API keys.")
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
            st.info("Cloud comparison is disabled. For a trusted local session, see README.md.")
    export_obj = {**result, "cloud": st.session_state.get("opinions", {})}
    st.download_button(
        "Download analysis · JSON",
        json.dumps(export_obj, indent=2, allow_nan=False),
        "leafy-v2-analysis.json",
        "application/json",
    )


left, right = st.columns([.85, 1.35], gap="large")
with left:
    tag("01  /  Leaf photo")
    mode = st.segmented_control(
        "Source", ["Example", "Upload"], default="Example", required=True,
        label_visibility="collapsed", width="stretch",
    )
    raw = None
    try:
        if mode == "Upload":
            if public_demo:
                st.caption("Your photo is processed in memory on the Streamlit server. Use a leaf photo without personal information.")
            upload = st.file_uploader("Choose one apple leaf photo", type=["jpg", "jpeg", "png", "webp"])
            if upload is not None:
                raw = upload.getvalue()
        else:
            selected = st.selectbox(
                "Choose a case", range(len(DEFAULT_CASES)),
                format_func=lambda i: DEFAULT_CASES[i][0], label_visibility="collapsed",
            )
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
        with st.expander("Image quality & leaf isolation (V2)"):
            qres = inspect_upload(image, preview_mask=HAS_CV2)
            qinfo = qres["quality"]
            if qinfo["ok"]:
                st.success(f"Quality OK · sharpness {qinfo['blur_score']:.0f} · brightness {qinfo['mean_brightness']:.0f}/255")
            else:
                for w in qinfo["warnings"]:
                    st.warning(w)
            if HAS_CV2:
                if st.checkbox("Preview disease-aware leaf mask", value=False, key="mask_prev_" + str(st.session_state.photo_id)):
                    mc1, mc2 = st.columns(2)
                    mc1.image(ImageOps.contain(image, (360, 360)), caption="Original", width="stretch")
                    if qres["masked_preview"] is not None:
                        mm = qres["mask_meta"]
                        mc2.image(
                            ImageOps.contain(qres["masked_preview"], (360, 360)),
                            caption=f"Adaptive ({mm['strategy']}, {mm['fg_frac']:.0%} leaf)",
                            width="stretch",
                        )
            else:
                st.caption("Basic CPU quality checks active (adaptive GrabCut mask preview available when OpenCV is installed locally).")

    use_tta = st.checkbox("Use 4-view TTA (recommended)", value=True, key="v2_use_tta")
    v23 = (not public_demo and use_tta and
           st.checkbox("Preview local V2.3 on next analysis", value=False))
    preview = (not public_demo and use_tta and not v23 and
               st.checkbox("Preview V2.1 controller on next analysis", value=False))
    start = st.button("Analyze leaf", type="primary", width="stretch", disabled=image is None)
    st.caption("The first run downloads verified Leafy V2 weights from GitHub Release `v2.0-kaggle-t4` (~158 MB + CLIP).")

with right:
    tag("02  /  Analysis")
    if start:
        with st.spinner("Loading Leafy V2 models and examining this leaf…"):
            try:
                pipe, mode_tag = load_pipeline(v23)
                if mode_tag in ("v2", "v2.3"):
                    out = pipe.analyze(image, use_tta=use_tta)
                    if preview:
                        from leafy.v2.controller_v21 import apply
                        out = (apply(out[0]), out[1])
                else:
                    out = pipe.analyze(image)
                st.session_state.analysis = (*out, mode_tag)
            except Exception as exc:
                st.error(f"Analysis failed ({type(exc).__name__}). Check connectivity or release asset checksums.")
    if "analysis" in st.session_state:
        res_obj, maps_obj, mode_tag = st.session_state.analysis
        pipe, _ = load_pipeline(mode_tag == "v2.3")
        show_result(res_obj, maps_obj, image, pipe, mode_tag)
    else:
        st.title("What does the leaf show?")
        st.write("Choose an example or upload a clear photo of a single apple leaf. Keep the leaf centered and in focus.")
        with st.container(border=True):
            tag("Leafy V2 pipeline")
            st.markdown("**ConvNeXt-Tiny + EfficientNet-B3 (Kaggle T4)**  \nFine-tuned on 5,411 deduplicated AppleLeaf9 + PlantVillage photos with validation-fitted temperature scaling.")
            st.markdown("**Grad-CAM overlays**  \nSee which regions influenced each model’s prediction.")
            st.markdown("**Five similar leaves + OOD check**  \nCLIP ViT-B/32 retrieval over 5,411 training leaves flags conflicting evidence and unusual uploads.")
        st.caption("Supported labels · " + " · ".join(label(k) for k in LABELS))

st.divider()
st.caption("Research prototype · Apple leaves only. Always verify agricultural decisions with a qualified agronomist.")
with st.expander("How reliable is Leafy V2 vs. V1?"):
    c1, c2, c3 = st.columns(3)
    with c1:
        tag("V2 Expanded Test · n=812")
        st.metric("Selective accuracy", "99.59%", "+0.14 pp after review")
        st.caption("725 accepted · 89.29% coverage · AURC 0.0011 · ConvNeXt-Tiny+TTA full-cov 98.77%")
    with c2:
        tag("Frozen V1 Test · n=90")
        st.metric("Selective accuracy", "98.68%", "+7.54 pp vs V1 (91.14%)")
        st.caption("76 accepted · 84.44% coverage · shared-error recall 66.67% (vs V1 25.00%)")
    with c3:
        tag("Cornell 2020 · n=1,559")
        st.metric("Selective accuracy", "96.19%", "+19.55 pp vs V1 (76.64%)")
        st.caption("944 accepted · 60.55% coverage · 20 fixed / 9 lost · 85.47% shared-error recall")
    st.caption(
        "At matched V1 coverage (85.12%, n=1,327), see FINAL_SUBMISSION.md and "
        "experiments/v2/expanded/RESULTS_T4.md for apples-to-apples comparisons and calibrated ablations. "
        "Shared source material limits strict orchard-level independence."
    )
