# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import os

from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from hy3dgen.texgen import Hunyuan3DPaintPipeline

model_root = os.environ.get('HY3DGEN_MODELS', '/home/admin/Hunyuan3D-2/models')
model_path = os.path.join(model_root, 'tencent', 'Hunyuan3D-2')
required_subdirs = [
    'hunyuan3d-dit-v2-0',
    'hunyuan3d-delight-v2-0',
    'hunyuan3d-paint-v2-0',
]
missing_subdirs = [name for name in required_subdirs if not os.path.isdir(os.path.join(model_path, name))]
if missing_subdirs:
    raise FileNotFoundError(
        f'Local model files are missing under {model_path}. Missing: {missing_subdirs}. '
        'Please place all model folders locally; this demo is configured for offline loading.'
    )

# Keep the demo offline by default. Remove these lines if you want online fallback.
os.environ.setdefault('HF_HUB_OFFLINE', '1')
pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path)
pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained(model_path, subfolder='hunyuan3d-paint-v2-0')

image_path = 'assets/demo1.png'
image = Image.open(image_path).convert("RGBA")
if image.mode == 'RGB':
    rembg = BackgroundRemover()
    image = rembg(image)

mesh = pipeline_shapegen(image=image)[0]
mesh = pipeline_texgen(mesh, image=image)
mesh.export('demo.glb')
