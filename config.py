MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_DEVICE = "cuda:0"
METHODS = ["gbp", "tkg"]

# Generation
TRIALS_OUT_DIR = "outputs/trials"
SIGMAS = [0.05, 0.1, 0.15, 0.25, 0.5, 0.75]
SHIFTS = [0.0, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]
SEEDS = [1234, 8523, 3011]
STEPS = 50
ACTIVE_PROMPTS = ", realistic, photo-realistic, 4K, high resolution, high quality"
NEGATIVE_PROMPTS = "background, character, cartoon, anime, text, fail, low resolution"
# keys are COCO class names which YOLO can check
PROMPTS = {
    "cat":      ["a gray british shorthair cat", "an orange tabby cat sitting", "a black cat standing"],
    "dog":      ["a golden retriever dog", "a small corgi dog", "a black labrador dog"],
    "cup":      ["a white ceramic coffee cup", "a red mug", "a glass teacup"],
    "bottle":   ["a glass water bottle", "a blue plastic bottle", "a wine bottle"],
    "chair":    ["a wooden chair", "a red armchair", "a modern office chair"],
    "apple":    ["a red apple", "a yellow apple", "an apple with a leaf"],
    "banana":   ["a ripe yellow banana", "a bunch of bananas", "a single banana"],
    "backpack": ["a blue hiking backpack", "a black school backpack", "a red backpack"],
}

# Evaluation
COMPARE_OUT_DIR = "outputs/compare"
FG_PADDING = 15
YOLO_THRESH = 0.25
REF_LAB_COLOR = [0, 177, 64]
DE_MAX = 25
BLEED_MAX = 0.2
MAX_STD = 10 # reduce to 5?

# Size-Aware Function
SA_SIGMAS = [0.05, 0.10, 0.15, 0.25, 0.50, 0.75]
SA_BEST_SHIFTS = [0.08, 0.08, 0.08, 0.07, 0.09, 0.12]