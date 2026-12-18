from .whisp_cut_node import WhispCut

# Written out as literals, here and nowhere else, so that a scanner that reads
# the source without importing it (ComfyUI-Manager's node list crawler) finds
# every node name in one place.
NODE_CLASS_MAPPINGS = {
    "WhispCut": WhispCut,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WhispCut": "WhispCut (Transcript Video Cutter)",
}

# `whisp_cut.js` is the node's panel: the preview, the timeline with the kept
# ranges, the transcript and the word-based cutting.
WEB_DIRECTORY = "./web"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
