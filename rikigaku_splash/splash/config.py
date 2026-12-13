from __future__ import annotations
_FLOAT_TINY: float = 2.2250738585072014e-308
from dataclasses import dataclass

@dataclass
class PhysicsLawConfig:
    """上級遊び人向け：いじると動きや見た目がダイレクトに変わる設定"""
    # --- 流れ・垂れ方 ---
    gravity_power: float = 1.0          # 重力の強さ（1.0が標準 / 3.0で滝のように垂れる / 0.2でゆっくり）
    viscosity_mult: float = 1.0         # ドロドロ度倍率（0.3でサラサラ / 3.0でネバネバ・スライム感）
    surface_tension_mult: float = 1.0   # 水滴のまとまり易さ（大きいほど丸く合体し、小さいほど細く散る）
    skin_slip_boost: float = 1.0        # 肌の撥水ツルツル度（大きいほど肌の上を水玉になって滑り落ちる）

    # --- 着弾・飛び散り ---
    world_scale_mult: float = 0.12       # 絵の中の縮尺スケール（0.35が人物サイズ準拠 / 1.0で画面原寸大の巨大滴）
    splash_wildness: float = 1.0        # 当たった瞬間の飛び散り荒さ（0.0できれいな丸 / 2.5で派手に弾け飛ぶ）
    jiggle_power: float = 1.0           # 水圧でプルプル揺れる強さ（0.0で揺れなし / 2.5で大きくプルンと揺れる）

    # --- 見た目・ツヤ感 ---
    gloss_power: float = 1.0            # 水滴のツヤ・光沢ハイライトの強さ
    rim_shadow_power: float = 1.0       # 水滴のフチ影の濃さ（0.0で影なし / 2.0で立体感強調）
    trail_remain_power: float = 1.0     # 垂れた跡（濡れ筋）の残り易さ

SIM_CONFIG = PhysicsLawConfig()
