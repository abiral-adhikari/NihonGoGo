"""Streamlit entry point for Japanese panel translation."""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

from layout import regions, paint


@st.cache_resource
def models():
    import easyocr
    import torch
    from manga_ocr import MangaOcr
    from transformers import MarianMTModel, MarianTokenizer

    name = "Helsinki-NLP/opus-mt-ja-en"
    reader = easyocr.Reader(["ja", "en"], gpu=torch.cuda.is_available())
    ocr = MangaOcr()
    # Use the published Safetensors conversion of the original Marian weights.
    translator = MarianMTModel.from_pretrained(
        name, revision="7e57f9dd9714983703666445b3f74c5639e0744a", use_safetensors=True
    ).eval()
    return reader, ocr, MarianTokenizer.from_pretrained(name), translator


def translate(image):
    reader, ocr, tokenizer, translator = models()
    boxes = regions(reader.readtext(np.asarray(image), detail=1), image.size)
    pairs = []
    output = image.copy()
    for box in boxes:
        japanese = ocr(image.crop(box)).strip()
        if not japanese:
            continue
        inputs = tokenizer(japanese, return_tensors="pt", truncation=True, max_length=512)
        prediction = translator.generate(**inputs, max_new_tokens=128)
        english = tokenizer.decode(prediction[0], skip_special_tokens=True).strip()
        if english:
            pairs.append({"Japanese": japanese, "English": english})
            paint(output, box, english)
    return output, pairs


def main():
    st.set_page_config(page_title="NihonGoGo", page_icon="📖", layout="wide")
    st.title("NihonGoGo")
    st.write("Translate Japanese dialogue in a manga panel. Compare each line with the original and save the English panel.")
    sample = st.checkbox("Use the example panel")
    upload = st.file_uploader("Choose a panel", type=["jpg", "jpeg", "png"], disabled=sample)
    if not sample and upload is None:
        return
    try:
        with Image.open("examples/test.jpg" if sample else upload) as source:
            if source.width * source.height > 16_000_000:
                st.error("Choose an image smaller than 16 megapixels.")
                return
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("Please select a readable PNG or JPEG.")
        return
    left, right = st.columns(2)
    left.image(image, caption="Original")
    st.caption("The first translation downloads OCR and translation weights. Processing runs locally.")
    if st.button("Translate panel", type="primary"):
        with st.spinner("Detecting regions and translating dialogue…"):
            output, pairs = translate(image)
        if not pairs:
            st.info("No translatable text was found. Try a clearer crop.")
            return
        right.image(output, caption="English")
        st.table(pairs)
        buffer = io.BytesIO()
        output.save(buffer, format="PNG")
        st.download_button("Download translated PNG", buffer.getvalue(), "translated.png",
                           "image/png", on_click="ignore")


if __name__ == "__main__":
    main()
