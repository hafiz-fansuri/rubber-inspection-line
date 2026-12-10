"""Self-check for the tile labelling rule. Run: python test_prepare.py"""
from PIL import Image, ImageDraw

from prepare_data import is_blank, tile_label

tile = (0, 0, 160, 160)
assert tile_label(tile, []) == "good"                                  # no defects at all
assert tile_label(tile, [(0, 10, 10, 40, 40)]) == "defect"             # box fully inside
assert tile_label(tile, [(0, 140, 10, 180, 40)]) == "defect"           # exactly half inside
assert tile_label(tile, [(0, 150, 10, 190, 40)]) is None               # only clipped -> skipped
assert tile_label(tile, [(0, 200, 200, 230, 230)]) == "good"           # box in another tile
assert tile_label(tile, [(0, 200, 200, 230, 230), (0, 5, 5, 20, 20)]) == "defect"  # any box counts
print("tile_label: all checks passed")

white = Image.new("RGB", (160, 160), (250, 250, 250))
assert is_blank(white)                                                 # background only
assert is_blank(Image.new("RGB", (160, 160), (60, 60, 60)))            # one flat colour
half = white.copy()
ImageDraw.Draw(half).rectangle((0, 0, 159, 89), fill=(70, 70, 70))     # 56% rubber, 44% background
assert not is_blank(half)
assert not is_blank(Image.effect_noise((160, 160), 20).convert("RGB")) # textured surface
print("is_blank: all checks passed")
