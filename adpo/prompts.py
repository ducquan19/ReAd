"""Description prompts used to elicit y_w (clean image) and y_l (adversarial image).

The 18 templates are listed in Appendix B of the ICLR 2026 version of AdPO.
The paper does not say how a template is chosen per image; we sample one
uniformly at random per image (``mode="random"``), or always use the first
template (``mode="fixed"``), which is the example given in Sec. 3.3.
"""
import random
from typing import List

ADPO_PROMPTS: List[str] = [
    "What is the content of the image?",
    "What does the image show?",
    "Describe the image in detail.",
    "What is the image illustrating?",
    "What is displayed in the image?",
    "Can you explain what is happening in the image?",
    "Provide a detailed description of the image.",
    "Summarize the main objects and elements in the picture.",
    "What objects or people are visible in the image?",
    "Describe the scene shown in the image.",
    "What kind of activity is depicted in the image?",
    "Give a comprehensive explanation of the image content.",
    "Identify and describe the key features of the image.",
    "What is the overall setting or environment shown in the picture?",
    "Provide a step-by-step breakdown of what you see in the image.",
    "Describe the relationships between the objects in the picture.",
    "What message or information does the image convey?",
    "Provide a caption that accurately summarizes the image.",
]


def sample_prompts(n: int, mode: str = "random", rng: random.Random = None) -> List[str]:
    if mode == "fixed":
        return [ADPO_PROMPTS[0]] * n
    if mode == "random":
        rng = rng or random
        return [rng.choice(ADPO_PROMPTS) for _ in range(n)]
    raise ValueError(f"unknown prompt mode: {mode}")
