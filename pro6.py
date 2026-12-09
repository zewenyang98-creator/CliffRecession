"""Profile 6：用现今实测剖面重建两种碎屑覆盖情景下的古岩壁。

将本脚本和 pro6_measured_profile.txt 放在同一目录，运行 python pro6.py。
模型在碎屑耗尽或到达回推上限时停止。终端报告平均水平后退距离，
并将两种情景绘制在 pro6.png 中。
"""

from dataclasses import dataclass
from math import atan2, cos, degrees, isfinite, radians, sin, tan
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, minimize_scalar


# ==================== 参数：更换剖面时从此处修改 ====================

PROFILE_NAME = "Profile 6"  # 图标题中的剖面名称。
MEASURED_PROFILE = "pro6_measured_profile.txt"  # 原始文件，跳过前两行后读取 X、Z 两列（m）。
OUTPUT_IMAGE = "pro6.png"  # 输出图片名，保存到脚本所在目录。
MEASURED_EXTENSION_X_M = 188.0  # 实测止于约 184.149 m，沿用旧 pro6 的末点高程水平延伸。

CONTACT_XZ_M = (91.5837804, 154.4190063)  # 现今岩壁与碎屑面交点 C 的 (X, Z)，m。
SCREE_TOES_XZ_M = ((159.751, 105.659), (188.0, 105.659))  # 两情景的外侧碎屑坡脚 (X, Z)，m。
# 两情景须共用同一水平基底高程。X 沿剖面向坡外增大，Z 向上增大。

PRESENT_CLIFF_ANGLE_DEG = None  # 现今裸露岩壁坡角，度。None 表示用 TXT 中 C 点以上数据拟合。
UPPER_REFERENCE_XZ_M = None  # 上部边界参考点 (X, Z)，m。None 表示自动拟合。
UPPER_GROUND_ANGLE_DEG = None  # 朝岩体内升高为正，单位度。None 表示自动拟合。
BASAL_ANGLE_DEG = None  # C 点以下基岩的等效坡角，度。None 表示用 TXT 拟合两个情景共有的基岩线。
FIT_RESAMPLE_COUNT = 500  # C 点以上沿剖面弧长等距重采样的点数。
FIT_MIN_SEGMENT_FRACTION = 0.15  # 自动分段拟合中，每段的最少点数比例。
BASAL_FIT_X_TOL_M = 1e-8  # 拟合基岩坡脚横坐标时的优化容限，m。

PARALLEL_RETREAT_SCENARIO_1_MM_PER_YR = 0.4  # 给定的水平后退速率，mm/年。 (scree scenario 1)
PARALLEL_RETREAT_SCENARIO_2_MM_PER_YR = 0.8  # 给定的水平后退速率，mm/年。 (scree scenario 2)
# 坡角变化率由现今裸露高度、坡角和后退速率推算，见 initialize()。
SCREE_POROSITY = 0.46  # 碎屑孔隙率（0.46 表示 46%）。松胀系数 B = 1/(1-P)。
MAX_LOOKBACK_YR = 14700.0  # 最大回推时长，年。
TIME_STEP_YR = 1.0  # 岩壁反演的名义时间步长，年。
RECESSION_DZ_M = 0.01  # 平均水平后退距离积分的高程步长，m。
AREA_TOL = 1e-8  # 截面积平衡和剩余碎屑面积的数值容限，m²。
HEIGHT_TOL = 1e-8  # 剖面几何和剩余碎屑厚度的数值容限，m。
DEPLETION_TIME_TOL_YR = 1e-12  # 求最后一个时间步时的数值容限，年。

FIGURE_SIZE_IN = (10.4, 3.1)
FIGURE_DPI = 320
ELEVATION_LIMITS_M = (98, 236)  # 图的高程范围。其他剖面可设为 None 自动缩放。


HERE = Path(__file__).resolve().parent
Point = tuple[float, float]
Line = tuple[float, float, float]


def line(point: Point, angle: float) -> Line:
    """用 a*x+b*z=c 表示直线，兼容竖直的岩壁。"""
    a, b = -sin(radians(angle)), cos(radians(angle))
    return a, b, a * point[0] + b * point[1]


def intersection(first: Line, second: Line) -> Point:
    a, b, c = first
    d, e, f = second
    det = a * e - b * d
    if abs(det) < 1e-13:
        raise ArithmeticError("两条边界平行，无法确定交点。")
    return (c * e - b * f) / det, (a * f - c * d) / det


def read_measured(path):
    measured = []
    with path.open(encoding="utf-8-sig") as stream:
        next(stream, None)
        next(stream, None)
        for row in stream:
            if row.strip():
                x, z = map(float, row.split())
                measured.append((x, z))
    if len(measured) < 2 or not all(isfinite(x) and isfinite(z) for x, z in measured):
        raise ValueError("实测剖面需要至少两个有效的 X、Z 数据点。")
    return sorted(measured)


def fit_present_geometry(measured):
    """将 C 以上剖面分为上部地面与裸露岩壁，最小化两段的垂直于直线的距离平方和。

    上部地面为自由直线，岩壁直线强制经过 C；两条直线相交得到模型崖顶。
    对每个候选分界，分别通过二阶矩矩阵的特征向量求直线方向。
    该分界是自动几何识别结果，不代表独立测定的地貌边界。
    """
    contact = np.array(CONTACT_XZ_M)
    points = np.array([point for point in measured
                       if point[0] <= contact[0] and point[1] >= contact[1]])
    if len(points) < 10:
        raise ValueError("C 点以上有效数据不足，无法拟合岩壁和上部地面。")
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if arc[-1] <= 0:
        raise ValueError("C 点以上剖面长度为零，无法拟合。")
    samples = np.linspace(0.0, arc[-1], FIT_RESAMPLE_COUNT)
    resampled = np.column_stack([np.interp(samples, arc, points[:, j]) for j in (0, 1)])
    minimum = max(3, int(FIT_RESAMPLE_COUNT * FIT_MIN_SEGMENT_FRACTION))
    if minimum * 2 >= FIT_RESAMPLE_COUNT:
        raise ValueError("拟合最小分段比例过大。")
    best = None
    for split in range(minimum, FIT_RESAMPLE_COUNT - minimum):
        upper_points = resampled[:split]
        reference = upper_points.mean(axis=0)
        centered = upper_points - reference
        wall_points = resampled[split:] - contact
        upper_values, upper_vectors = np.linalg.eigh(centered.T @ centered)
        wall_values, wall_vectors = np.linalg.eigh(wall_points.T @ wall_points)
        # 最小特征值即各段到拟合直线的距离平方和，单位 m²。
        score = upper_values[0] + wall_values[0]
        if best is None or score < best[0]:
            best = (score, reference, upper_vectors[:, -1], wall_vectors[:, -1])
    _, reference, upper_direction, wall_direction = best
    if upper_direction[0] < 0:
        upper_direction = -upper_direction
    upper_angle = degrees(atan2(-upper_direction[1], upper_direction[0]))
    gamma = degrees(atan2(abs(wall_direction[1]), abs(wall_direction[0])))
    return gamma, tuple(map(float, reference)), upper_angle


def fit_basal_angle(measured):
    """以实测地表约束等效基岩线，拟合 C 点与水平基底之间的岩面。"""
    x_c, z_c = CONTACT_XZ_M
    (toe_1, floor), (toe_2, _) = sorted(SCREE_TOES_XZ_M)
    measured_knots = measured[(measured[:, 0] > x_c) & (measured[:, 0] < toe_2), 0]
    knots = np.union1d(measured_knots, [x_c, toe_1, toe_2])

    def residual_integral(foot):
        x = np.union1d(knots, [foot])
        fitted = np.maximum(floor, z_c - (z_c - floor) * (x - x_c) / (foot - x_c))
        difference = np.interp(x, *measured.T) - fitted
        # 对分段线性的高差平方做积分。
        left, right = difference[:-1], difference[1:]
        return np.sum(np.diff(x) * (left**2 + left * right + right**2) / 3)

    fitted = minimize_scalar(
        residual_integral, bounds=(np.nextafter(x_c, toe_1), toe_1),
        method="bounded", options={"xatol": BASAL_FIT_X_TOL_M},
    )
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return degrees(atan2(z_c - floor, fitted.x - x_c))


@dataclass(frozen=True)
class Model:
    upper: Line
    parallel_retreat_m_per_yr: float
    angle_decline_deg_per_yr: float
    bulking_ratio: float


def initialize(gamma, upper_reference, upper_angle, basal_angle, parallel_retreat_mm_per_yr):
    origin_x, floor = SCREE_TOES_XZ_M[0]
    contact_x, contact_z = CONTACT_XZ_M
    contact = origin_x - contact_x, contact_z - floor
    upper = line((origin_x - upper_reference[0], upper_reference[1] - floor), upper_angle)
    if not (0 < basal_angle < gamma < 90 and -90 < upper_angle < gamma):
        raise ValueError("需满足 0 < 基岩坡角 < 现今岩壁坡角 < 90°，且上部地面坡角小于岩壁坡角。")
    crest = intersection(upper, line(contact, gamma))
    exposed_height = crest[1] - contact[1]
    if exposed_height <= 0:
        raise ValueError("现今崖顶必须高于 C 点。")
    retreat = parallel_retreat_mm_per_yr / 1000.0
    # 令平移与旋转对现今崖顶高程处的水平后退贡献相等。
    angle_decline = degrees(retreat * sin(radians(gamma)) ** 2 / exposed_height)
    model = Model(upper, retreat, angle_decline, 1.0 / (1.0 - SCREE_POROSITY))
    return model, origin_x - crest[0]


@dataclass(frozen=True)
class State:
    contact_x: float
    crest_x: float
    angle: float
    toe_x: float


class Section:
    def __init__(self, toe, model, bed_angle, crest_x, gamma):
        self.model = model
        self.xc, self.zc = CONTACT_XZ_M
        toe_x, self.floor = toe
        self.slope = tan(radians(bed_angle))
        self.foot = self.xc + (self.zc - self.floor) / self.slope
        if toe_x < self.foot - HEIGHT_TOL:
            raise ValueError("设定的基岩坡脚须在两个碎屑坡脚的内侧或与之重合。")
        a, b, c = model.upper
        self.upper_slope = a / b
        self.upper_intercept = self.floor + (c - a * SCREE_TOES_XZ_M[0][0]) / b
        self.present = State(self.xc, crest_x, gamma, toe_x)

    def bed(self, x):
        return np.maximum(self.floor, self.zc - self.slope * (x - self.xc))

    def upper(self, x):
        return self.upper_intercept + self.upper_slope * x

    def rock(self, x, state):
        wall = self.bed(state.contact_x) + tan(radians(state.angle)) * (state.contact_x - x)
        return np.where(x < state.crest_x, self.upper(x), np.where(x < state.contact_x, wall, self.bed(x)))

    def mean_horizontal_recession(self, older):
        """Integrate old minus modern x between the lower crest and the rejoin."""
        rock_x = [
            np.array([state.crest_x, state.contact_x, self.foot])
            for state in (self.present, older)
        ]
        rock_z = [
            self.rock(x, state)
            for x, state in zip(rock_x, (self.present, older))
        ]
        top = min(rock_z[0][0], rock_z[1][0])
        bottom = rock_z[1][1]  # The old rock face rejoins the present fitted bed here.
        if top <= bottom:
            raise ValueError("The cliff faces have no shared elevation interval above the rejoin.")

        # 最后一个高程步精确止于积分上界。
        z = np.arange(bottom, top, RECESSION_DZ_M)
        z = np.r_[z[z < top], top]
        present_x, older_x = [
            np.interp(z, elevations[::-1], distances[::-1])
            for elevations, distances in zip(rock_z, rock_x)
        ]
        mean = float(np.trapezoid(older_x - present_x, z) / (top - bottom))
        return mean, bottom, top

    def talus(self, state):
        x = np.array([state.contact_x, self.foot, state.toe_x])
        rock_z = self.bed(x)
        surface = np.interp(x, [state.contact_x, state.toe_x], [rock_z[0], self.floor])
        thickness = surface - rock_z
        return float(np.trapezoid(thickness, x)), float(thickness.min()), float(thickness.max())

    def rock_step(self, newer, dt):
        # Reverse translation at constant elevation. The older contact is the
        # intersection of the translated newer wall with the surviving rock.
        slope = tan(radians(newer.angle))
        contact = newer.contact_x + self.model.parallel_retreat_m_per_yr * dt / (1 - self.slope / slope)
        angle = newer.angle + self.model.angle_decline_deg_per_yr * dt
        if contact >= self.foot or angle >= 90:
            raise ValueError("Cliff reached the limit of the fitted flank geometry.")
        wall_slope = tan(radians(angle))
        crest = (self.bed(contact) + wall_slope * contact - self.upper_intercept) / (self.upper_slope + wall_slope)
        older = State(contact, crest, angle, self.foot)
        x = np.unique([newer.crest_x, older.crest_x, newer.contact_x, older.contact_x])
        change = self.rock(x, older) - self.rock(x, newer)
        if min(change) < -HEIGHT_TOL or crest >= contact:
            raise ValueError("Backstep would remove rock or reverse the cliff geometry.")
        return older, float(np.trapezoid(change, x))

def reconstruct(section):
    """逐步回推，以面积守恒更新碎屑坡脚。"""
    state = section.present
    initial_area, _, max_h = section.talus(state)
    area = initial_area
    age = restored = 0.0
    while age < MAX_LOOKBACK_YR and (area > AREA_TOL or max_h > HEIGHT_TOL):
        dt = min(TIME_STEP_YR, MAX_LOOKBACK_YR - age)
        old, rock = section.rock_step(state, dt)
        bulking = section.model.bulking_ratio
        if bulking * rock > area:
            def balance(span):
                return bulking * section.rock_step(state, span)[1] - area

            dt = brentq(balance, 0, dt, xtol=DEPLETION_TIME_TOL_YR)
            old, rock = section.rock_step(state, dt)

        # 碎屑楔面积 = 接触点距基底的高度 × 两坡脚间距 / 2。
        target = area - bulking * rock
        h = section.bed(old.contact_x) - section.floor
        toe = section.foot + 2 * max(0, target) / h
        candidate = State(old.contact_x, old.crest_x, old.angle, float(toe))
        remaining, min_h, max_h = section.talus(candidate)
        if (min_h < -HEIGHT_TOL or abs(remaining - target) > AREA_TOL
                or not section.foot - HEIGHT_TOL <= toe <= state.toe_x + HEIGHT_TOL):
            raise ValueError(f"{age + dt:g} 年处无法同时满足面积平衡与碎屑坡脚约束。")
        state = candidate
        age += dt
        restored += rock
        area = remaining
        if abs(area - (initial_area - bulking * restored)) > AREA_TOL:
            raise RuntimeError("累计面积预算与剖面面积不一致。")
    return age, state, area


def plot(ax, section, measured, result, case):
    age, older, area = result
    present = section.present
    x_min, x_max = measured[[0, -1], 0]
    x_fill = np.array([present.contact_x, section.foot, present.toe_x])
    z_fill = section.bed(x_fill)
    h_fill = np.interp(x_fill, [present.contact_x, present.toe_x], [z_fill[0], section.floor])
    ax.fill_between(x_fill, z_fill, h_fill, color="#dddddd", alpha=0.6, linewidth=0,
                    label=f"Scree area ({section.talus(present)[0]:.1f} m²)")
    ax.plot(*measured.T, color="#999999", alpha=0.5, lw=1.1, label="Measured present profile")
    age_label = f"{age:,.0f} yrs ago"
    for state, style, color, alpha, width, label in (
        (present, "-", "#b59bc9", 0.8, 1.05, "Cliff profile (present, idealized)"),
        (older, "--", "#7447a8", 0.35, 2.2, "Cliff profile (original, idealized)"),
    ):
        x = np.array([x_min, state.crest_x, state.contact_x, section.foot, x_max])
        ax.plot(x, section.rock(x, state), style, color=color, alpha=alpha, lw=width, label=label)
    for state, style, label in ((present, "-", "Scree profile (present)"),
                                (older, "--", f"Scree profile ({age_label})")):
        if state is older and area <= AREA_TOL:
            continue
        z = section.bed(state.contact_x)
        ax.plot([state.contact_x, state.toe_x], [z, section.floor], style, color="#dba16b", lw=1.05, label=label)
    for state, label, offset, ha, va in ((present, "C", (-6,-5), "right", "top"),
                                         (older, "C′", (6,5), "left", "bottom")):
        z = section.bed(state.contact_x)
        ax.scatter(state.contact_x, z, s=22, facecolors="#aaaaaa", edgecolors="black", lw=0.5, zorder=1.75)
        ax.annotate(label, (state.contact_x, z), xytext=offset, textcoords="offset points", ha=ha, va=va,
                    fontsize=8, color="#555555")
    ax.set(title=f"{PROFILE_NAME} (scree scenario {case})", xlabel="Distance x (m)", ylabel="Elevation z (m)",
           xlim=(x_min, x_max), ylim=ELEVATION_LIMITS_M)
    legend = ax.legend(loc="upper right", fontsize=7.5, framealpha=1, edgecolor="#555555")
    legend.get_frame().set_linewidth(0.55)
    ax.set_axisbelow("line")
    ax.grid(alpha=0.2)


def main():
    measured = np.asarray(read_measured(HERE / MEASURED_PROFILE))
    # 延伸点只加入内存，供坡脚范围检查、拟合下部基岩和绘图使用。
    if measured[-1, 0] < MEASURED_EXTENSION_X_M:
        measured = np.vstack((measured, [MEASURED_EXTENSION_X_M, measured[-1, 1]]))
    x_c, z_c = CONTACT_XZ_M
    (toe_1, floor), (toe_2, other_floor) = sorted(SCREE_TOES_XZ_M)
    if floor != other_floor or not (floor < z_c and measured[0, 0] <= x_c < toe_1 < toe_2 <= measured[-1, 0]):
        raise ValueError("检查 C 点、坡脚与实测数据的范围。两情景需共用水平基底。")
    retreat_rates = (PARALLEL_RETREAT_SCENARIO_1_MM_PER_YR, PARALLEL_RETREAT_SCENARIO_2_MM_PER_YR)
    positive_parameters = (*retreat_rates, MAX_LOOKBACK_YR, TIME_STEP_YR, RECESSION_DZ_M)
    if not (0 <= SCREE_POROSITY < 1 and all(isfinite(v) and v > 0 for v in positive_parameters)):
        raise ValueError("检查孔隙率、后退速率和计算步长。")

    gamma = PRESENT_CLIFF_ANGLE_DEG
    upper_reference = UPPER_REFERENCE_XZ_M
    upper_angle = UPPER_GROUND_ANGLE_DEG
    if gamma is None or upper_reference is None or upper_angle is None:
        fitted_gamma, fitted_reference, fitted_upper = fit_present_geometry(measured)
        gamma = fitted_gamma if gamma is None else gamma
        upper_reference = fitted_reference if upper_reference is None else upper_reference
        upper_angle = fitted_upper if upper_angle is None else upper_angle
    basal_angle = BASAL_ANGLE_DEG
    if basal_angle is None:
        basal_angle = fit_basal_angle(measured)
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE_IN, layout="constrained")
    for case, (toe, ax, retreat_rate) in enumerate(zip(SCREE_TOES_XZ_M, axes, retreat_rates), 1):
        model, crest_x = initialize(gamma, upper_reference, upper_angle, basal_angle, retreat_rate)
        section = Section(toe, model, basal_angle, crest_x, gamma)
        result = reconstruct(section)
        recession, _, _ = section.mean_horizontal_recession(result[1])
        print(f"Scree scenarios {case}_Average horizontal recession distance: {recession:.3f} m")
        plot(ax, section, measured, result, case)
    fig.savefig(HERE / OUTPUT_IMAGE, dpi=FIGURE_DPI, facecolor="white")
    plt.show()


if __name__ == "__main__":
    main()
