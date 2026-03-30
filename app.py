import streamlit as st
import torch
import numpy as np
from PIL import Image
import open_clip
from transformers import BlipProcessor, BlipForConditionalGeneration

# --------------------------------------------------
# CONFIG & PREPARATION
# --------------------------------------------------
st.set_page_config(page_title="Validated Zero Shot Classifier", layout="wide")
st.title("Zero Shot Image Classification")
st.write("BiomedCLIP + RemoteCLIP + AgriCLIP + BLIP (Strict Domain Validation)")

device = "cpu"
ENTROPY_THRESHOLD = 0.75

# --------------------------------------------------
# DOMAIN SETTINGS
# --------------------------------------------------
DOMAIN_CONFIG = {
    "Lung X-ray": {
        "keywords": ["x-ray", "radiograph", "scan", "chest", "lung", "ribs", "medical", "body"],
        "note": "⚠️ **Note:** Please upload **only Lung X-ray images** to get a valid output.",
        "labels": ["pneumonia", "Normal"],
        "forbidden": ["leaf", "plant", "tree", "car", "building", "street", "skin", "face", "flower", "food", "animal"],
    },
    "Skin Disease": {
        "keywords": ["skin", "human", "rash", "mole", "lesion", "dermatology", "hand", "arm", "face", "body"],
        "note": "⚠️ **Note:** Please upload **only Clinical Skin images**to get a valid output.",
        "labels": ["Normal Skin", "eczema", "Melanoma", "psoriasis"],
        "forbidden": ["x-ray", "skeleton", "satellite", "aerial", "map", "building", "car", "leaf", "forest", "mountain"],
    },
    "Satellite Imagery": {
        "keywords": ["aerial", "satellite", "view", "map", "earth", "ground", "terrain", "infrastructure", "city", "river"],
        "note": "⚠️ **Note:** Please upload **only Satellite or Aerial view images**to get a valid output.",
        "labels": ["HIGHWAY", "RIVER", "INDUSTRIAL", "FOREST", "CROP"],
        "forbidden": ["close up", "leaf", "plant", "flower", "finger", "hand", "microscope", "human", "face", "macro"],
    },
    "Agriculture": {
        "keywords": ["leaf", "plant", "crop", "tree", "flower", "stem", "nature", "agriculture", "farm", "garden","mold","green"],
        "note": "⚠️ **Note:** Please upload **only Leaf images**to get a valid output.",
        "labels": ["POWDERY_MILDEW", "HEALTHY", "RUST", "EARLY BLIGHT", "LATE BLIGHT"],
        "forbidden": ["x-ray", "bone", "chest", "human", "car", "building", "city", "highway", "satellite", "map"],
    }
}

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------
@st.cache_resource
def load_models():
    # BiomedCLIP
    biomed_model, _, biomed_preprocess = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    biomed_tokenizer = open_clip.get_tokenizer("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    # RemoteCLIP
    remote_model, _, remote_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    remote_tokenizer = open_clip.get_tokenizer("ViT-B-32")
    # AgriCLIP
    agri_model, _, agri_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", 
    pretrained="laion2b_s34b_b79k",
    precision='fp32'
)
    agri_tokenizer = open_clip.get_tokenizer("ViT-B-32")
    agrii_model, _, agrii_preprocess = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    agrii_tokenizer = open_clip.get_tokenizer("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    # BLIP
    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device).eval()
    
    return (biomed_model, biomed_preprocess, biomed_tokenizer, 
            remote_model, remote_preprocess, remote_tokenizer, 
            agri_model, agri_preprocess, agri_tokenizer, 
            blip_processor, blip_model)

(biomed_model, biomed_preprocess, biomed_tokenizer, 
 remote_model, remote_preprocess, remote_tokenizer, 
 agri_model, agri_preprocess, agri_tokenizer, 
 blip_processor, blip_model) = load_models()

# # --------------------------------------------------
# PROMPT TEMPLATES
# --------------------------------------------------



templates = {
    "Lung X-ray": {
        "pneumonia": [
            "a chest x-ray showing clear signs of pneumonia",
            "a lung radiograph with cloudy opacities indicating infection",
            "a medical scan with fluid accumulation in the lungs",
            "a chest x-ray with white patches in the pulmonary fields",
            "a radiology image of bacterial pneumonia in the lobes",
            "a chest radiograph showing consolidation of lung tissue",
            "an x-ray with blurred costophrenic angles due to infection",
            "a medical imaging showing viral pneumonia patterns",
            "a lung scan with dense infiltrates in the lower lobes",
            "a diagnostic chest x-ray positive for pneumonia"
        ],
        "Normal": [
            "a normal chest x-ray with clear lung fields",
            "a healthy lung radiograph without any opacities",
            "a chest x-ray showing a clear heart and diaphragm silhouette",
            "a medical scan of a healthy human chest",
            "a radiograph with no visible signs of infection or fluid",
            "a clear and healthy pulmonary x-ray",
            "a normal radiology scan of the thoracic cavity",
            "a chest x-ray with well-defined lung boundaries",
            "a lung scan showing no consolidation or infiltrates",
            "a standard healthy chest radiograph"
        ]
    },
    "Skin Disease": {
        "Normal Skin": [
            "a clinical photo of healthy human skin",
            "a dermatology image showing clear skin texture",
            "normal skin without any lesions or rashes",
            "a close-up of healthy skin with even pigmentation",
            "a medical photo of smooth and healthy epidermis",
            "skin surface with no signs of dermatological disease",
            "a clear patch of healthy human skin",
            "a dermatology scan showing no abnormalities",
            "a photo of skin with natural and healthy appearance",
            "healthy skin tissue in a clinical setting"
        ],
        "eczema": [
            "a dermatology image showing an active eczema flare-up",
            "red irritated patches of skin caused by eczema",
            "a clinical photo of atopic dermatitis",
            "dry scaly skin with inflammatory eczema redness",
            "an itchy red rash consistent with eczema",
            "a close-up of inflamed and cracked eczema skin",
            "eczema patches on the surface of the skin",
            "skin showing chronic allergic dermatitis",
            "a dermatology image of weeping or crusty eczema",
            "a red bumpy skin rash typical of eczema"
        ],
        "Melanoma": [
            "a dermatology image of a malignant melanoma lesion",
            "a dark irregular mole with asymmetrical borders",
            "a clinical photo of a suspicious skin cancer growth",
            "a melanoma lesion with varying shades of black and brown",
            "a large irregular skin mole showing signs of melanoma",
            "a cancerous skin lesion with jagged edges",
            "a dermatology scan of a spreading melanoma",
            "a dark pigmented skin growth that is evolving",
            "a biopsy-ready lesion showing melanoma characteristics",
            "an abnormal skin mole with uneven diameter"
        ],
        "psoriasis": [
            "a dermatology image showing thick psoriasis scales",
            "red skin patches covered with silvery white scales",
            "a clinical photo of plaque psoriasis",
            "thickened red skin consistent with psoriasis",
            "a close-up of silvery scales on an inflamed skin base",
            "psoriasis plaques on the elbows or knees",
            "a dermatology scan of chronic plaque psoriasis",
            "inflamed skin with distinct scaly build-up",
            "a photo showing psoriatic lesions on the body",
            "an autoimmune skin reaction showing psoriasis features"
        ]
    },
    "Satellite Imagery": {
        "HIGHWAY": [
            "a satellite view of a multi-lane highway road",
            "an aerial image of a major transportation corridor",
            "a remote sensing view of a paved highway",
            "a satellite photo of a road stretching across a landscape",
            "an orbital view showing a highway intersection",
            "a long linear road structure in a satellite map",
            "aerial imagery of a freeway passing through terrain",
            "a top-down view of a highway with vehicles",
            "a satellite scan of a national highway route",
            "remote sensing data showing asphalt road infrastructure"
        ],
        "RIVER": [
            "a satellite image of a winding river channel",
            "an aerial view of a blue water body flowing through land",
            "a remote sensing image of a natural river system",
            "a satellite photo showing a river delta",
            "an orbital view of a river cutting through the earth",
            "a top-down view of a river with surrounding banks",
            "satellite imagery showing a river's path through vegetation",
            "a remote sensing scan of a freshwater river",
            "an aerial photo of a river meandering through a valley",
            "a satellite map view of a large river structure"
        ],
        "INDUSTRIAL": [
            "a satellite image of a large industrial complex",
            "an aerial view of factories and warehouses",
            "remote sensing imagery of an industrial zone",
            "a satellite photo showing manufacturing facilities",
            "an orbital view of industrial buildings and infrastructure",
            "a top-down view of an industrial park with large roofs",
            "satellite imagery of oil refineries or power plants",
            "a remote sensing scan showing industrial land use",
            "an aerial photo of a factory with chimneys and storage",
            "a satellite map showing heavy industrial development"
        ],
        "FOREST": [
            "a satellite image of a dense green forest canopy",
            "an aerial view of a large woodland area",
            "remote sensing imagery of a thick forest",
            "a satellite photo showing vast forest vegetation",
            "an orbital view of a tropical rainforest",
            "a top-down view of a forested landscape",
            "satellite imagery showing deep green tree coverage",
            "a remote sensing scan of a protected forest zone",
            "an aerial photo showing a forest with natural textures",
            "a satellite map of a heavily timbered area"
        ],
        "CROP": [
            "a satellite image of organized agricultural crop fields",
            "an aerial view of rectangular farmland and crops",
            "remote sensing imagery of actively growing crops",
            "a satellite photo showing a grid of farm fields",
            "an orbital view of circular crop irrigation patterns",
            "a top-down view of multi-colored agricultural fields",
            "satellite imagery showing seasonal crop growth",
            "a remote sensing scan of rural croplands",
            "an aerial photo of harvested or green crop areas",
            "a satellite map showing precision agriculture fields"
        ]
    },
    "Agriculture": {
        "POWDERY_MILDEW": [
            "a leaf covered in white powdery fungal mildew",
            "a plant leaf with white flour-like fungal spots",
            "a close-up of a leaf infected with powdery mildew",
            "a crop leaf showing white dusty fungal growth",
            "a leaf surface with white patches of mildew",
            "a plant showing symptoms of a powdery mildew infection",
            "a leaf with widespread white fungal spores",
            "a close-up of a leaf with a powdery coating",
            "a leaf with white mold typical of powdery mildew",
            "a plant leaf struggling with white fungal disease"
        ],
        "HEALTHY": [
            "a perfectly clean green leaf with no brown spots",
    "a healthy plant leaf without any orange rust or fungal spots",
    "a leaf with a uniform green surface and no lesions",
    "a disease-free leaf that is not infected with rust",
    "a clean leaf without any powdery mildew or blight",
        ],
        "RUST": [
            "a leaf with orange and brown rust spots",
            "a plant leaf showing fungal rust pustules",
            "a leaf with small raised orange rust lesions",
            "a crop leaf infected with reddish-brown rust",
            "a close-up of rust disease on a plant leaf",
            "a leaf with brownish-orange fungal infection",
            "a plant leaf covered in rusty colored spots",
            "a leaf showing signs of cereal or crop rust",
            "a close-up of orange spores on a green leaf",
            "a plant leaf with scattered brown rust infections"
        ],
        "EARLY BLIGHT": [
            "a leaf with dark brown spots and concentric rings",
            "a plant leaf showing symptoms of early blight",
            "a leaf with target-like brown spots",
            "a tomato or potato leaf with early blight lesions",
            "a leaf with irregular dark brown blighted areas",
            "a close-up of a leaf with early stage blight",
            "a plant leaf with yellowing around brown spots",
            "a leaf showing early fungal blight decay",
            "a leaf with small dark necrotic spots",
            "a plant leaf infected with alternaria blight"
        ],
        "LATE BLIGHT": [
            "a leaf with large water-soaked dark lesions",
            "a plant leaf showing severe late blight decay",
            "a leaf with dark greasy-looking blight patches",
            "a crop leaf dying from a late blight infection",
            "a close-up of white mold on late blight lesions",
            "a leaf with rapid browning and decay from blight",
            "a plant leaf showing advanced late blight symptoms",
            "a leaf with large necrotic patches on the edges",
            "a leaf showing signs of late stage fungal rot",
            "a plant leaf heavily infected with phytophthora blight"
        ]
    }
}
# --------------------------------------------------
# EXPLANATION BLOCK
# --------------------------------------------------
explanations = {
"Lung X-ray": {
"pneumonia":
"""

The uploaded chest X-ray image appears to indicate pneumonia.  

Pneumonia is a lung infection that causes inflammation in the air sacs, which may fill with fluid or pus.  

Common visual indicators in X-rays include cloudy regions or opacities in the lung fields.  

Early detection is important because pneumonia can affect breathing and oxygen exchange.  

Medical professionals typically confirm the diagnosis using radiological evaluation and clinical symptoms.

""",



"Normal":

"""

The chest X-ray image appears to show healthy lungs with no visible infection.  

Normal lungs in radiographs usually show clear lung fields without abnormal opacities.  

The diaphragm and lung boundaries appear well defined in healthy scans.  

This suggests that the lungs are functioning normally without signs of pneumonia or infection.  

A medical professional would still review the image alongside patient symptoms for confirmation.

"""

},



"Skin Disease": {



"eczema":

"""

The image appears to show signs consistent with eczema.  

Eczema is a skin condition that causes redness, inflammation, dryness, and itching.  

It often appears as irritated patches of skin with uneven texture.  

Environmental triggers, allergies, or immune responses may cause flare-ups.  

Dermatologists typically diagnose eczema through visual inspection and medical history.

""",



"Melanoma":

"""

The image may contain characteristics associated with melanoma.  

Melanoma is a serious form of skin cancer that develops in pigment-producing cells.  

Visual indicators can include dark, irregularly shaped lesions with uneven borders.  

Early detection is critical because melanoma can spread to other organs.  

A dermatologist should examine suspicious lesions and may perform a biopsy.

""",



"psoriasis":

"""

The image appears to show features consistent with psoriasis.  

Psoriasis is a chronic autoimmune condition that causes rapid skin cell buildup.  

This results in thick, red patches with silvery scales on the skin.  

The condition may cause itching or discomfort depending on severity.  

Medical treatment usually focuses on reducing inflammation and slowing skin cell growth.

""",



"Normal Skin":

"""

The image appears to show healthy skin without visible dermatological abnormalities.  

Normal skin typically has an even tone and smooth surface texture.  

There are no visible lesions, scales, or inflammatory patches in the image.  

This suggests that the skin does not currently show signs of common dermatological diseases.  

However, regular skin monitoring is still recommended for early detection of conditions.

"""

},



"Satellite Imagery": {



"HIGHWAY":

"""

The satellite image appears to contain a highway or major roadway.  

Highways are large transportation corridors designed for high-speed vehicle movement.  

From satellite imagery, they appear as long linear structures crossing landscapes.  

They connect cities, industrial zones, and transportation hubs.  

Remote sensing is commonly used to monitor infrastructure development and urban planning.

""",



"RIVER":

"""

The satellite image likely shows a river or flowing water body.  

Rivers appear as long winding structures that transport water across landscapes.  

They are important for agriculture, ecosystems, and human settlements.  

Satellite imagery is often used to monitor river flow, flooding, and environmental changes.  

Remote sensing helps researchers track water resources over time.

""",



"FOREST":

"""

The satellite image appears to contain dense forest vegetation.  

Forests typically appear as large green areas with textured canopy patterns in aerial imagery.  

They play a critical role in maintaining biodiversity and regulating climate.  

Satellite monitoring is widely used to detect deforestation and vegetation changes.  

Remote sensing helps scientists study environmental conservation.

""",

   

"CROP":

"""

The satellite image appears to contain agricultural crop fields.  

Crop areas usually appear as organized patches or grids with varying shades of green or brown depending on growth stages.  

They are essential for food production and rural economies.  

Satellite imagery is widely used to monitor crop health, irrigation, and yield prediction.  

Remote sensing helps in precision agriculture and sustainable farming practices.

""",



"INDUSTRIAL":

"""

The satellite image appears to contain industrial areas or facilities.  

Industrial regions often appear as clusters of large buildings, warehouses, and infrastructure with geometric patterns.  

They are associated with manufacturing, production, and economic activities.  

Satellite imagery is used to monitor industrial expansion, pollution, and land use changes.  

Remote sensing supports urban planning and environmental impact assessment.

"""

},



"Agriculture": {



"POWDERY_MILDEW":

"""

The plant leaf in the image appears to show powdery mildew infection.  

Powdery mildew is a fungal disease that creates white powder-like patches on leaves.  

It can reduce photosynthesis and weaken plant health if untreated.  

This disease spreads quickly in humid environments with limited airflow.  

Farmers usually manage it using fungicides and improved crop management practices.

""",



"RUST":

"""

The plant leaf shows symptoms consistent with rust disease.  

Rust infections create orange or brown spots on the leaf surface.  

This fungal disease spreads through airborne spores.  

Severe infections can reduce crop yield and plant health.  

Agricultural monitoring helps detect plant diseases early for better crop protection.

""",



"EARLY BLIGHT":

"""

The leaf may show symptoms of early blight disease.  

Early blight is a fungal infection commonly affecting tomato and potato plants.  

It often produces circular brown spots with concentric rings on leaves.  

If left untreated, the disease may spread across the plant.  

Proper crop rotation and fungicide treatment help control early blight.

""",



"LATE BLIGHT":

"""

The leaf may be affected by late blight disease.  

Late blight is a severe plant disease that affects crops such as potatoes and tomatoes.  

Symptoms often include dark lesions and rapid leaf decay.  

The disease spreads quickly in cool and humid conditions.  

Early detection helps farmers take preventive measures to protect crops.

""",



"HEALTHY":

"""

The plant leaf appears healthy with no visible disease symptoms.  

Healthy leaves typically have a uniform green color and smooth surface.  

There are no visible fungal spots, discoloration, or lesions.  

This indicates that the plant is likely growing under good conditions.  

Regular monitoring helps maintain crop health and productivity.

"""

}



}

# --------------------------------------------------
# UI SETUP & GATEKEEPER
# --------------------------------------------------
selected_domain = st.sidebar.selectbox("Select Domain", list(DOMAIN_CONFIG.keys()))
st.info(DOMAIN_CONFIG[selected_domain]["note"])

uploaded_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, width=400)
    
    # 1. BLIP CAPTIONING (The Gatekeeper)
    blip_inputs = blip_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        caption_ids = blip_model.generate(
            **blip_inputs, 
            num_beams=5, 
            max_new_tokens=50, 
            min_length=50,
            repetition_penalty=5.5
        )
    caption = blip_processor.decode(caption_ids[0], skip_special_tokens=True).lower()
    
    # Check if any "Forbidden" word is in the BLIP caption
    forbidden_found = any(bad_word in caption for bad_word in DOMAIN_CONFIG[selected_domain]["forbidden"])
    
    # Check if at least one "Required" keyword is present
    keyword_match = any(word in caption for word in DOMAIN_CONFIG[selected_domain]["keywords"])

    if forbidden_found or not keyword_match:
        st.error("❌ Invalid Image for this Domain")
        st.warning(f"AI Observation: {caption.capitalize()}")
        st.stop()

    # 2. RUN CLASSIFICATION
    labels = DOMAIN_CONFIG[selected_domain]["labels"]
    text_queries = []
    label_mapping = []
    for label in labels:
        for prompt in templates[selected_domain][label]:
            text_queries.append(prompt)
            label_mapping.append(label)

    with torch.no_grad():
        if selected_domain in ["Lung X-ray", "Skin Disease", "Agriculture"]:
            img_in = biomed_preprocess(image).unsqueeze(0).to(device)
            txt_in = biomed_tokenizer(text_queries)
            curr_model = biomed_model
        elif selected_domain == "Agriculture":
            # UPDATED: Use BiomedCLIP for Agriculture to detect spots better
            img_in = agrii_preprocess(image).unsqueeze(0).to(device)
            txt_in = agrii_tokenizer(text_queries)
            curr_model = biomed_model
        else: # Satellite
            img_in = remote_preprocess(image).unsqueeze(0).to(device)
            txt_in = remote_tokenizer(text_queries)
            curr_model = remote_model

        image_features = curr_model.encode_image(img_in)
        text_features = curr_model.encode_text(txt_in)
        logits = (100.0 * image_features @ text_features.T).softmax(dim=-1)
        
        # --- CALIBRATION LOGIC ---
        probs = logits.cpu().numpy()[0]
        disease_indicators = ["spots", "brown", "yellow", "dry", "withered", "hole", "lesion", "infected", "mold", "white", "rust", "diseased"]
        
        if any(word in caption for word in disease_indicators):
            for i, label in enumerate(label_mapping):
                if label in ["HEALTHY", "Normal", "Normal Skin"]:
                    probs[i] *= 0.1 # Veto the 'Healthy' result if BLIP sees symptoms
        
        probs = probs / np.sum(probs) 
        best_idx = np.argmax(probs)
        predicted_class = label_mapping[best_idx]
        conf = probs[best_idx]

        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        norm_entropy = entropy / np.log2(len(text_queries))

    # 3. RESULTS OUTPUT
    if norm_entropy > ENTROPY_THRESHOLD:
        st.error("❌ Classification Error: Image is too ambiguous.")
    else:
        st.success(f"Analysis Complete: **{predicted_class}**")
        st.metric("Confidence Score", f"{conf:.2%}")
        
        # Displaying the natural 2-line BLIP text
        st.subheader("🔍 Visual AI Observation")
        st.write(f"*{caption.capitalize()}.*")
        
        st.divider()
        st.subheader("🩺 Professional Explanation")
        st.write(explanations[selected_domain][predicted_class])