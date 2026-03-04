import pandas as pd
import numpy as np
import random
import copy
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PatchCollection
from collections import defaultdict
import time
import uuid

# --------------------------------------------------------------------------------
# 数据文件路径（请根据实际位置修改）
# --------------------------------------------------------------------------------
DATA_PATH = "/home/ubuntu/steel/钢材数据0811.xlsx"

# ==============================
# 货物类
# ==============================
class Cargo:
    def __init__(self, id, owner_id, cargo_type, length, width, height,
                 weight, quantity, port_num, group_id=None):
        self.id = id
        self.owner_id = owner_id
        self.cargo_type = cargo_type
        self.length = length
        self.width = width
        self.height = height
        self.weight = weight
        self.quantity = quantity
        self.port_num = port_num                     # 目的港序号
        self.group_id = group_id                     # 用于非单一货物分组
        self.position = None                         # (x, y, z)
        self.rotation = False                         # False:长对y, True:宽对y
        self.roll_moment_after = 0.0                  # 装载后累计横向力矩
        self.pitch_moment_after = 0.0                 # 装载后累计纵向力矩
        self.used_balance_point = False               # 是否使用平衡装载点
        self.task_id = None                           # 任务序号
        self.loaded = False
        self.loading_order = None                     # 装载顺序
        self.uuid = str(uuid.uuid4())                 # 唯一标识符
        self.rotation_info = None

    def get_dimensions(self):
        """返回尺寸 (x方向宽度, y方向长度, z方向高度)"""
        if self.rotation:
            return self.width, self.length, self.height
        return self.length, self.width, self.height

    def get_footprint(self):
        if self.position is None:
            return (0, 0, 0, 0)
        x, y, z = self.position
        l, w, h = self.get_dimensions()
        return (x, y, x + w, y + l)

    def get_origin_based_footprint(self):
        if self.position is None:
            return (0, 0, 0, 0)
        x, y, z = self.position
        l, w, h = self.get_dimensions()
        return (x, y, x + w, y + l)

    def get_volume(self):
        return self.length * self.width * self.height

    def get_base_area(self):
        return self.length * self.width

    def get_longest_edge(self):
        return max(self.length, self.width, self.height)

    def get_perimeter(self):
        return 2 * (self.length + self.width)


# ==============================
# 装载点类
# ==============================
class LoadingPoint:
    def __init__(self, x, y, z, weight_limit=None, type_limit=None, rotation_limit=None,
                 is_balance=False, generated_by=None, task_id=None, port_num=None):
        self.x = x
        self.y = y
        self.z = z
        self.weight_limit = weight_limit
        self.type_limit = type_limit
        self.rotation_limit = rotation_limit
        self.is_balance = is_balance
        self.generated_by = generated_by
        self.task_id = task_id
        self.port_num = port_num

    def __repr__(self):
        return f"LP({self.x:.1f},{self.y:.1f},{self.z:.1f})"


# ==============================
# 货舱类（核心）
# ==============================
class Hold:
    def __init__(self):
        # 货舱尺寸（模型V1.1）
        self.length = 40.0        # y轴方向
        self.width = 20.0         # x轴方向
        self.height = 4.5         # z轴方向

        # 船舶载重参数
        self.max_weight = 3000000           # kg
        self.max_roll_moment = 1500000       # 横向最大力矩 (y方向)
        self.max_pitch_moment = 2000000      # 纵向最大力矩 (x方向)

        # 力矩原点 (船舱中心) (y, x, z)
        self.moment_origin = (20.0, 10.0, 0.0)

        # 状态变量
        self.loaded_cargos = []
        self.failed_cargos = []
        self.current_weight = 0.0
        self.roll_moment = 0.0
        self.pitch_moment = 0.0

        # 装载点集合
        self.loading_points = [LoadingPoint(0, 0, 0)]
        self.balance_points = [LoadingPoint(self.width, self.length, 0,
                                            is_balance=True)]
        self.backup = None
        self.reshuffle_count = 0            # 装载倒垛次数
        self.cargo_type_colors = {}          # 用于绘图

    # ------------------------------------ 备份与恢复 ------------------------------------
    def create_full_backup(self):
        return {
            'loaded_cargos': copy.deepcopy(self.loaded_cargos),
            'failed_cargos': copy.deepcopy(self.failed_cargos),
            'current_weight': self.current_weight,
            'roll_moment': self.roll_moment,
            'pitch_moment': self.pitch_moment,
            'loading_points': copy.deepcopy(self.loading_points),
            'balance_points': copy.deepcopy(self.balance_points),
            'reshuffle_count': self.reshuffle_count
        }

    def restore_from_backup(self, backup):
        self.loaded_cargos = backup['loaded_cargos']
        self.failed_cargos = backup['failed_cargos']
        self.current_weight = backup['current_weight']
        self.roll_moment = backup['roll_moment']
        self.pitch_moment = backup['pitch_moment']
        self.loading_points = backup['loading_points']
        self.balance_points = backup['balance_points']
        self.reshuffle_count = backup['reshuffle_count']

    # ------------------------------------ 装载点排序 ------------------------------------
    def sort_loading_points(self):
        self.loading_points.sort(key=lambda p: (p.z, p.x, p.y))

    def sort_balance_points(self):
        self.balance_points.sort(key=lambda p: (p.z, -p.x, -p.y))

    # ------------------------------------ 生成新装载点 ------------------------------------
    def add_loading_points(self, cargo, point):
        if point.z != 0:
            return
        x, y, z = point.x, point.y, point.z
        l, w, h = cargo.length, cargo.width, cargo.height
        if cargo.rotation:
            l, w = w, l
        if not point.is_balance:
            new_points = [
                LoadingPoint(x, y, z + h, cargo.weight, cargo.cargo_type,
                             cargo.rotation, False, cargo, cargo.task_id, cargo.port_num),
                LoadingPoint(x, y + l, z, cargo.weight, cargo.cargo_type,
                             cargo.rotation, False, cargo, cargo.task_id, cargo.port_num),
                LoadingPoint(x + w, y, z, cargo.weight, cargo.cargo_type,
                             cargo.rotation, False, cargo, cargo.task_id, cargo.port_num)
            ]
            self.loading_points.extend(new_points)
            self.sort_loading_points()
        else:
            new_points = [
                LoadingPoint(x + w, y + l, z + h, cargo.weight, cargo.cargo_type,
                             cargo.rotation, True, cargo, cargo.task_id, cargo.port_num),
                LoadingPoint(x, y + l, z, cargo.weight, cargo.cargo_type,
                             cargo.rotation, True, cargo, cargo.task_id, cargo.port_num),
                LoadingPoint(x + w, y, z, cargo.weight, cargo.cargo_type,
                             cargo.rotation, True, cargo, cargo.task_id, cargo.port_num)
            ]
            self.balance_points.extend(new_points)
            self.sort_balance_points()

    # ------------------------------------ 根据装载点获取货物左下角位置 ------------------------------------
    def get_cargo_position(self, cargo, point):
        l, w, h = cargo.length, cargo.width, cargo.height
        if cargo.rotation:
            l, w = w, l
        if point.is_balance:
            x = point.x - w
            y = point.y - l
            return (x, y, point.z)
        else:
            return (point.x, point.y, point.z)

    # ------------------------------------ 约束检查 ------------------------------------
    def check_weight_constraint(self, cargo):
        return self.current_weight + cargo.weight <= self.max_weight

    def check_space_constraint(self, cargo, position):
        x, y, z = position
        l, w, h = cargo.length, cargo.width, cargo.height
        if cargo.rotation:
            l, w = w, l
        if x < 0 or x + w > self.width or y < 0 or y + l > self.length or \
           z < 0 or z + h > self.height:
            return False
        return True

    def calculate_moment(self, cargo, position):
        x, y, z = position
        l, w, h = cargo.get_dimensions()
        center_x = x + w / 2
        center_y = y + l / 2
        dx = center_x - self.moment_origin[1]
        dy = center_y - self.moment_origin[0]
        roll_moment = cargo.weight * dy
        pitch_moment = cargo.weight * dx
        return roll_moment, pitch_moment

    def check_stability_constraint(self, cargo, position):
        roll, pitch = self.calculate_moment(cargo, position)
        if abs(self.roll_moment + roll) > self.max_roll_moment:
            return False
        if abs(self.pitch_moment + pitch) > self.max_pitch_moment:
            return False
        return True

    def check_collision(self, cargo, position, eps=1e-6):
        x1, y1, z1 = position
        l1, w1, h1 = cargo.get_dimensions()
        a_xmin, a_ymin = x1, y1
        a_xmax, a_ymax = x1 + w1, y1 + l1
        a_zmin, a_zmax = z1, z1 + h1

        for other in self.loaded_cargos:
            x2, y2, z2 = other.position
            l2, w2, h2 = other.get_dimensions()
            b_xmin, b_ymin = x2, y2
            b_xmax, b_ymax = x2 + w2, y2 + l2
            b_zmin, b_zmax = z2, z2 + h2

            collision_x = (a_xmin < b_xmax - eps) and (a_xmax > b_xmin + eps)
            collision_y = (a_ymin < b_ymax - eps) and (a_ymax > b_ymin + eps)
            collision_z = (a_zmin < b_zmax - eps) and (a_zmax > b_zmin + eps)

            if collision_x and collision_y and collision_z:
                return True
        return False

    def check_point_constraint(self, cargo, point):
        if point.z == 0:
            return True
        if cargo.weight > point.weight_limit:
            return False
        if cargo.cargo_type != point.type_limit:
            return False
        if cargo.rotation != point.rotation_limit:
            return False
        return True

    def check_task_id_constraint(self, cargo, point):
        if point.task_id is not None and cargo.task_id != point.task_id:
            return False
        return True

    def check_reshuffle(self, cargo, point):
        if cargo.quantity == 1 and point.z != 0 and point.generated_by is not None:
            if cargo.port_num > point.generated_by.port_num:
                return True
        return False

    def check_overhang_constraint(self, cargo, position, lower_cargo, eps=0.001):
        x, y, z = position
        if cargo.rotation:
            upper_w = cargo.length
            upper_l = cargo.width
        else:
            upper_w = cargo.width
            upper_l = cargo.length

        lower_x, lower_y, lower_z = lower_cargo.position
        if lower_cargo.rotation:
            lower_w = lower_cargo.length
            lower_l = lower_cargo.width
        else:
            lower_w = lower_cargo.width
            lower_l = lower_cargo.length

        upper_xmin = x
        upper_xmax = x + upper_w
        upper_ymin = y
        upper_ymax = y + upper_l

        lower_xmin = lower_x
        lower_xmax = lower_x + lower_w
        lower_ymin = lower_y
        lower_ymax = lower_y + lower_l

        if (upper_xmin < lower_xmin - eps or
            upper_xmax > lower_xmax + eps or
            upper_ymin < lower_ymin - eps or
            upper_ymax > lower_ymax + eps):
            return False
        return True

    # ------------------------------------ 放置货物 ------------------------------------
    def place_cargo(self, cargo, point):
        position = self.get_cargo_position(cargo, point)
        cargo.used_balance_point = point.is_balance

        if not self.check_space_constraint(cargo, position):
            return False, None
        if self.check_collision(cargo, position):
            return False, None
        if not self.check_stability_constraint(cargo, position):
            return False, None
        if self.check_reshuffle(cargo, point):
            self.reshuffle_count += 1

        if cargo.quantity == 1 and cargo.rotation and point.z != 0 and point.generated_by is not None:
            if not self.check_overhang_constraint(cargo, position, point.generated_by):
                return False, None

        cargo.position = position
        cargo.loaded = True
        self.loaded_cargos.append(cargo)
        self.current_weight += cargo.weight
        roll, pitch = self.calculate_moment(cargo, position)
        self.roll_moment += roll
        self.pitch_moment += pitch
        cargo.roll_moment_after = self.roll_moment
        cargo.pitch_moment_after = self.pitch_moment

        if point in self.loading_points:
            self.loading_points.remove(point)
        elif point in self.balance_points:
            self.balance_points.remove(point)

        if point.z == 0:
            self.add_loading_points(cargo, point)

        return True, position

    # ------------------------------------ 装载单一货物 ------------------------------------
    def load_single_cargo(self, cargo, loading_order):
        cargo.loading_order = loading_order
        if not self.check_weight_constraint(cargo):
            self.failed_cargos.append((cargo, "超出载重限制"))
            return False

        points_to_try = self.loading_points + self.balance_points
        for point in points_to_try:
            if point.z != 0:
                if not self.check_point_constraint(cargo, point):
                    continue
            cargo.rotation = False
            success, _ = self.place_cargo(cargo, point)
            if success:
                return True
            cargo.rotation = True
            success, _ = self.place_cargo(cargo, point)
            if success:
                cargo.rotation_info = "旋转成功"
                return True
            cargo.rotation = False

        self.failed_cargos.append((cargo, "超出空间限制"))
        return False

    # ------------------------------------ 装载非单一货物（组）------------------------------------
    def load_group_cargo(self, group_cargos, loading_order_start):
        loaded_count = 0
        first_cargo = group_cargos[0]
        first_cargo.loading_order = loading_order_start

        if not self.check_weight_constraint(first_cargo):
            self.failed_cargos.append((first_cargo, "超出载重限制"))
            return loaded_count

        z0_points = [p for p in self.loading_points + self.balance_points if p.z == 0]
        first_loaded = False
        for point in z0_points:
            for rotation in [False, True]:
                first_cargo.rotation = rotation
                success, _ = self.place_cargo(first_cargo, point)
                if success:
                    first_loaded = True
                    loaded_count += 1
                    break
            if first_loaded:
                break
        if not first_loaded:
            self.failed_cargos.append((first_cargo, "超出空间限制"))
            return loaded_count

        first_rotation = first_cargo.rotation

        # 后续每个货物使用递增的装载序号
        for i, cargo in enumerate(group_cargos[1:], start=1):
            cargo.loading_order = loading_order_start + i   # 每个货物不同序号
            if not self.check_weight_constraint(cargo):
                self.failed_cargos.append((cargo, "超出载重限制"))
                continue

            same_task_points = [p for p in self.loading_points + self.balance_points
                                if p.task_id == first_cargo.task_id]
            other_points = [p for p in self.loading_points + self.balance_points
                            if p.task_id != first_cargo.task_id]

            cargo_loaded = False
            for point in same_task_points + other_points:
                if point.z != 0:
                    if not self.check_point_constraint(cargo, point):
                        continue
                cargo.rotation = first_rotation
                success, _ = self.place_cargo(cargo, point)
                if success:
                    cargo_loaded = True
                    loaded_count += 1
                    break
            if not cargo_loaded:
                self.failed_cargos.append((cargo, "超出空间限制"))
                # 注意：这里不再继续放置该组后面的货物，因为已失败
                return loaded_count
        return loaded_count

    # ------------------------------------ 装载指标计算 ------------------------------------
    def calculate_metrics(self):
        total_weight = self.current_weight
        roll_moment = abs(self.roll_moment)
        pitch_moment = abs(self.pitch_moment)
        total_moment = roll_moment + pitch_moment
        weight_efficiency = total_weight / self.max_weight * 100
        total_base_area = sum(c.get_base_area() for c in self.loaded_cargos)
        hold_base_area = self.width * self.length
        area_efficiency = total_base_area / hold_base_area * 100
        overhang_count = 0
        for cargo in self.loaded_cargos:
            if cargo.quantity == 1 and cargo.rotation and cargo.position[2] > 0:
                overhang_count += 1
        return {
            'total_weight': total_weight,
            'roll_moment': roll_moment,
            'pitch_moment': pitch_moment,
            'total_moment': total_moment,
            'weight_efficiency': weight_efficiency,
            'area_efficiency': area_efficiency,
            'reshuffle_count': self.reshuffle_count,
            'overhang_count': overhang_count
        }

    # ------------------------------------ 绘制装载图（钢材类型颜色区分）------------------------------------
    def plot_loading(self, filename=None):
        """
        绘制装载俯视图，钢材类型合并为五大类英文图例，仅标注货物编号。
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        import numpy as np

        fig, ax = plt.subplots(figsize=(14, 10))

        # 绘制货舱边界
        rect = patches.Rectangle((0, 0), self.width, self.length, linewidth=2,
                                 edgecolor='black', facecolor='none')
        ax.add_patch(rect)

        # 钢材类型 → 五大英文类别映射
        type_mapping = {
            # Coils 钢卷
            '冷轧卷': 'Coils',
            '热轧卷': 'Coils',
            '镀锌卷': 'Coils',
            '螺纹钢卷': 'Coils',
            # Plates 钢板
            '冷轧钢板': 'Plates',
            '热轧钢板': 'Plates',
            # Ingots 钢锭
            '钢锭': 'Ingots',
            # Tubes 钢管
            '矩形钢管': 'Tubes',
            '圆形钢管': 'Tubes',
            # Sections 型钢
            '型钢': 'Sections',
        }

        # 收集所有出现的大类
        categories = set()
        for cargo in self.loaded_cargos:
            cat = type_mapping.get(cargo.cargo_type, 'Other')
            categories.add(cat)
        categories = sorted(categories)          # 排序保证颜色顺序固定

        # 为每个大类分配颜色（使用 tab10 调色板前 5 色）
        colors = plt.cm.tab10(np.linspace(0, 1, len(categories)))
        cat_color = {cat: colors[i] for i, cat in enumerate(categories)}

        # 绘制每个货物
        for cargo in self.loaded_cargos:
            x, y, z = cargo.position
            l, w, h = cargo.get_dimensions()     # l: y方向长度, w: x方向宽度

            # 确定该货物所属大类
            cat = type_mapping.get(cargo.cargo_type, 'Other')
            color = cat_color.get(cat, 'gray')

            # 绘制矩形
            rect = patches.Rectangle((x, y), w, l, linewidth=1.5,
                                     edgecolor='black', facecolor=color, alpha=0.7)
            ax.add_patch(rect)

            # 在矩形中心标注货物编号
            brightness = np.mean(color[:3])
            text_color = 'white' if brightness < 0.5 else 'black'
            ax.text(x + w / 2, y + l / 2, str(cargo.id),
                    ha='center', va='center', fontsize=8, fontweight='bold',
                    color=text_color)

        # 设置坐标轴
        ax.set_xlim(-1, self.width + 1)
        ax.set_ylim(-1, self.length + 1)
        ax.set_aspect('equal')
        ax.set_title('Finished Steel Loading Diagram', fontsize=14, fontweight='bold')
        ax.set_xlabel('Width (m)', fontsize=12)
        ax.set_ylabel('Length (m)', fontsize=12)

        # 创建图例（五大类）
        legend_patches = [patches.Patch(color=cat_color[cat], alpha=0.7, label=cat)
                          for cat in categories]
        ax.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left',
                  borderaxespad=0., fontsize=10)

        plt.tight_layout()
        if filename:
            plt.savefig(filename, bbox_inches='tight', dpi=300)
        else:
            plt.show()

    # ------------------------------------ 辅助函数：检查两个货物XY平面是否重叠 ------------------------------------
    def _check_xy_overlap(self, cargo1, cargo2, eps=0.05):
        """检查两个货物在XY平面是否有重叠，考虑容差"""
        x1, y1 = cargo1.position[0], cargo1.position[1]
        w1, l1 = cargo1.get_dimensions()[0:2]
        x2, y2 = cargo2.position[0], cargo2.position[1]
        w2, l2 = cargo2.get_dimensions()[0:2]

        return (x1 < x2 + w2 - eps and x1 + w1 > x2 + eps and
                y1 < y2 + l2 - eps and y1 + l1 > y2 + eps)

    # ------------------------------------ 生成卸货顺序（大论文原方法）------------------------------------
    def generate_unloading_sequence(self):
        """目的港升序，同港内装载序号降序，同序号按UUID稳定排序"""
        return sorted(self.loaded_cargos,
                      key=lambda c: (c.port_num, -c.loading_order, c.uuid))

    # ------------------------------------ 完整卸货过程模拟（简化版）------------------------------------
    def simulate_unloading(self):
        """
        按目的港升序、同港内装载序号降序卸货。
        简化处理：只记录倒垛次数，不移开放回，仅从列表中移除当前货物。
        """
        hold_copy = copy.deepcopy(self)
        unloading_seq = hold_copy.generate_unloading_sequence()
        port_moments = {}
        port_reshuffle = defaultdict(int)
        unloading_log = []
        stability_violations = 0
        eps_z = 0.1

        # print("\n===== 卸货模拟调试开始 =====")
        total_steps = len(unloading_seq)
        step = 0

        # 为快速查找上层货物，建立索引（按位置）
        for cargo in unloading_seq:
            step += 1
            current_port = cargo.port_num
            # print(f"\n【调试】步骤 {step}: 正在处理货物 {cargo.id} (UUID: {cargo.uuid[:8]}) (目的港 {current_port})，位置 {cargo.position}")

            # 找出所有直接堆叠在上方的货物（按z升序）
            above_cargos = []
            for other in hold_copy.loaded_cargos:
                if other == cargo or other.uuid == cargo.uuid:
                    continue
                # 检查是否直接位于上方（其他货物的z == 当前货物顶部）
                if abs(other.position[2] - (cargo.position[2] + cargo.height)) < eps_z and \
                   hold_copy._check_xy_overlap(cargo, other, eps=0.1):
                    above_cargos.append(other)

            # 按z坐标升序排序（从下到上）
            above_cargos.sort(key=lambda c: c.position[2])
            # print(f"【调试】找到上层货物数量: {len(above_cargos)}，ID列表: {[c.id for c in above_cargos]}")

            # 记录倒垛次数（每个上层货物计一次倒垛）
            if above_cargos:
                port_reshuffle[current_port] += len(above_cargos)
                # print(f"【调试】记录倒垛次数 {len(above_cargos)}，当前累计 {port_reshuffle[current_port]}")

            # 卸下当前货物（从列表中移除，更新力矩和重量）
            hold_copy.loaded_cargos.remove(cargo)
            rm, pm = hold_copy.calculate_moment(cargo, cargo.position)
            hold_copy.roll_moment -= rm
            hold_copy.pitch_moment -= pm
            hold_copy.current_weight -= cargo.weight
            # print(f"【调试】卸下货物 {cargo.id} (UUID: {cargo.uuid[:8]})，当前剩余货物数: {len(hold_copy.loaded_cargos)}")

            # 检查稳性违规
            if abs(hold_copy.roll_moment) > self.max_roll_moment:
                stability_violations += 1
            if abs(hold_copy.pitch_moment) > self.max_pitch_moment:
                stability_violations += 1

            unloading_log.append({
                'step': step,
                'port': current_port,
                'cargo_id': cargo.id,
                'roll_moment_after': abs(hold_copy.roll_moment),
                'pitch_moment_after': abs(hold_copy.pitch_moment),
                'reshuffle_this_step': len(above_cargos)
            })

            # 检查当前港口是否卸完
            remaining_in_port = [c for c in hold_copy.loaded_cargos if c.port_num == current_port]
            if not remaining_in_port and current_port not in port_moments:
                port_moments[current_port] = (abs(hold_copy.roll_moment), abs(hold_copy.pitch_moment))
                # print(f"【调试】港口 {current_port} 卸完，记录力矩: {port_moments[current_port]}")

        # print("\n===== 卸货模拟结束 =====")
        # if hold_copy.loaded_cargos:
        #     print("【调试】警告：卸货完成后仍有货物残留在船上！")
        #     print("残留货物ID:", [c.id for c in hold_copy.loaded_cargos])
        #     print("残留货物UUID:", [c.uuid[:8] for c in hold_copy.loaded_cargos])
        #     print("残留货物数量:", len(hold_copy.loaded_cargos))
        # else:
        #     print("【调试】所有货物已卸完，船上无残留。")
        # print("港口力矩记录:", port_moments)
        # print("各港口倒垛次数:", dict(port_reshuffle))
        # print("稳性违规次数:", stability_violations)

        return port_moments, port_reshuffle, unloading_log, stability_violations

    # ------------------------------------ 验证装载重叠 ------------------------------------
    def verify_loading(self):
        errors = []
        for i, cargo1 in enumerate(self.loaded_cargos):
            for j, cargo2 in enumerate(self.loaded_cargos[i+1:], i+1):
                if self._check_collision_between(cargo1, cargo2):
                    errors.append((cargo1, cargo2))
        return errors

    def _check_collision_between(self, cargo1, cargo2, eps=1e-6):
        x1, y1, z1 = cargo1.position
        l1, w1, h1 = cargo1.get_dimensions()
        x2, y2, z2 = cargo2.position
        l2, w2, h2 = cargo2.get_dimensions()
        overlap_x = (x1 < x2 + w2 - eps) and (x1 + w1 > x2 + eps)
        overlap_y = (y1 < y2 + l2 - eps) and (y1 + l1 > y2 + eps)
        overlap_z = (z1 < z2 + h2 - eps) and (z1 + h1 > z2 + eps)
        return overlap_x and overlap_y and overlap_z

    def check_all_overhang(self):
        overhang_issues = []
        for cargo in self.loaded_cargos:
            if cargo.rotation and cargo.position[2] > 0:
                supporting_cargos = []
                for lower in self.loaded_cargos:
                    if lower == cargo:
                        continue
                    lower_x, lower_y, lower_z = lower.position
                    lower_w, lower_l, lower_h = lower.get_dimensions()
                    cargo_x, cargo_y, cargo_z = cargo.position
                    cargo_w, cargo_l, cargo_h = cargo.get_dimensions()
                    if abs(lower_z + lower_h - cargo_z) < 0.001:
                        overlap_x = (cargo_x < lower_x + lower_w) and (cargo_x + cargo_w > lower_x)
                        overlap_y = (cargo_y < lower_y + lower_l) and (cargo_y + cargo_l > lower_y)
                        if overlap_x and overlap_y:
                            supporting_cargos.append(lower)
                if supporting_cargos:
                    total_support_area = 0
                    for sup in supporting_cargos:
                        sup_w, sup_l, _ = sup.get_dimensions()
                        overlap_xmin = max(cargo_x, sup.position[0])
                        overlap_xmax = min(cargo_x + cargo_w, sup.position[0] + sup_w)
                        overlap_ymin = max(cargo_y, sup.position[1])
                        overlap_ymax = min(cargo_y + cargo_l, sup.position[1] + sup_l)
                        if overlap_xmax > overlap_xmin and overlap_ymax > overlap_ymin:
                            overlap_area = (overlap_xmax - overlap_xmin) * (overlap_ymax - overlap_ymin)
                            total_support_area += overlap_area
                    cargo_area = cargo_w * cargo_l
                    support_ratio = total_support_area / cargo_area * 100
                    if support_ratio < 99.9:
                        overhang_issues.append((cargo, supporting_cargos, support_ratio))
                else:
                    overhang_issues.append((cargo, [], 0.0))
        return overhang_issues

    def is_stacked(self, cargo1, cargo2):
        x1, y1, z1 = cargo1.position
        l1, w1, h1 = cargo1.get_dimensions()
        x2, y2, z2 = cargo2.position
        l2, w2, h2 = cargo2.get_dimensions()
        overlap_x = (x1 < x2 + w2) and (x1 + w1 > x2)
        overlap_y = (y1 < y2 + l2) and (y1 + l1 > y2)
        adjacent_z = abs((z1 + h1) - z2) < 0.01 or abs((z2 + h2) - z1) < 0.01
        return overlap_x and overlap_y and adjacent_z


# ==============================
# NSGA-II 多目标优化算法（修改适应度函数）
# ==============================
class NSGAII:
    def __init__(self, cargos, hold, pop_size=50, max_gen=250, no_improve_gen=150,
                 crossover_rate=0.95, mutation_rate=0.1, weight1=1.0, weight2=1.0):
        self.cargos = cargos
        self.hold = hold
        self.pop_size = pop_size
        self.max_gen = max_gen
        self.no_improve_gen = no_improve_gen
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.weight1 = weight1
        self.weight2 = weight2
        self.grouped_cargos = self._group_cargos()
        self.population = self._initialize_population()
        self.best_individuals = []
        self.fitness_history = []
        self.gen_fitness1_history = []
        self.gen_fitness2_history = []
        self.gen_weighted_sum_history = []
        self.global_best_individual = None
        self.global_best_fitness = None
        self.global_best_weighted_sum = float('inf')
        self.global_best_hold = None
        self.global_best_gen = 0
        self.selected_solution_info = {}

    def _group_cargos(self):
        """
        将原始货物列表按数量分组：
        - 对于 quantity>1 的货物，生成多个个体，每个个体拥有独立 UUID
        - 对于 quantity=1 的货物，作为单个体处理，同样重新生成 UUID
        返回列表，每个元素是一个包含同一任务ID所有个体的列表。
        """
        grouped = []
        group_id = 1
        single_cargos = []
        for cargo in self.cargos:
            if cargo.quantity > 1:
                group = []
                for i in range(cargo.quantity):
                    c = copy.deepcopy(cargo)
                    c.group_id = group_id
                    c.task_id = group_id
                    c.uuid = str(uuid.uuid4())        # 为每个个体生成唯一标识
                    group.append(c)
                grouped.append(group)
                group_id += 1
            else:
                c = copy.deepcopy(cargo)
                c.group_id = group_id
                c.task_id = group_id
                c.uuid = str(uuid.uuid4())            # 同样生成唯一标识
                single_cargos.append([c])
                group_id += 1
        return single_cargos + grouped

    def _initialize_population(self):
        population = []
        for _ in range(self.pop_size):
            individual = copy.deepcopy(self.grouped_cargos)
            random.shuffle(individual)
            population.append(individual)
        return population

    # ------------------------------------ 修改后的适应度评估 ------------------------------------
    def evaluate_fitness(self, individual):
        hold = copy.deepcopy(self.hold)
        task_loading_status = {}
        loading_order = 1
        for group in individual:
            if len(group) == 1:
                cargo = group[0]
                success = hold.load_single_cargo(cargo, loading_order)
                if success:
                    tid = cargo.task_id
                    if tid not in task_loading_status:
                        task_loading_status[tid] = {'total': 1, 'loaded': 1}
                    else:
                        task_loading_status[tid]['total'] += 1
                        task_loading_status[tid]['loaded'] += 1
                # 无论成功与否，装载序号均递增
                loading_order += 1
            else:
                loaded_count = hold.load_group_cargo(group, loading_order)
                tid = group[0].task_id
                task_loading_status[tid] = {'total': len(group), 'loaded': loaded_count}
                loading_order += len(group)      # 组内每个货物独立序号，所以增加组长度

        # 部分装载惩罚 a
        a_partial = sum(1 for s in task_loading_status.values() if 0 < s['loaded'] < s['total'])

        # 卸货模拟，获得稳性违规次数 c 和总倒垛次数 b
        port_moments, port_reshuffle, unloading_log, stability_violations = hold.simulate_unloading()
        c = stability_violations
        b = sum(port_reshuffle.values())        # 卸货总倒垛次数

        metrics = hold.calculate_metrics()
        fitness1 = -(metrics['total_weight']) / 1000 + a_partial * 100 + c * 10
        fitness2 = metrics['total_moment'] / 10000 + b * 1
        weighted_sum = self.weight1 * fitness1 + self.weight2 * fitness2

        return [fitness1, fitness2], hold, a_partial, c, b, weighted_sum

    def fast_non_dominated_sort(self, population, fitness_values):
        fronts = [[]]
        domination_count = [0] * len(population)
        dominated_solutions = [[] for _ in range(len(population))]

        for i in range(len(population)):
            for j in range(len(population)):
                if i == j:
                    continue
                if self.dominates(fitness_values[i], fitness_values[j]):
                    dominated_solutions[i].append(j)
                elif self.dominates(fitness_values[j], fitness_values[i]):
                    domination_count[i] += 1

        for i in range(len(population)):
            if domination_count[i] == 0:
                fronts[0].append(i)

        i = 0
        while fronts[i]:
            next_front = []
            for idx in fronts[i]:
                for dominated_idx in dominated_solutions[idx]:
                    domination_count[dominated_idx] -= 1
                    if domination_count[dominated_idx] == 0:
                        next_front.append(dominated_idx)
            i += 1
            if next_front:
                fronts.append(next_front)
            else:
                break
        return fronts

    def dominates(self, fitness1, fitness2):
        better_or_equal = all(f1 <= f2 for f1, f2 in zip(fitness1, fitness2))
        strictly_better = any(f1 < f2 for f1, f2 in zip(fitness1, fitness2))
        return better_or_equal and strictly_better

    def crowding_distance(self, front, fitness_values):
        num_individuals = len(front)
        if num_individuals == 0:
            return [0.0] * num_individuals
        num_objectives = len(fitness_values[0])
        distances = [0.0] * num_individuals
        for obj_idx in range(num_objectives):
            indexed_fitness = [(i, fitness_values[front[i]][obj_idx]) for i in range(num_individuals)]
            indexed_fitness.sort(key=lambda x: x[1])
            min_val = indexed_fitness[0][1]
            max_val = indexed_fitness[-1][1]
            if abs(max_val - min_val) < 1e-10:
                continue
            distances[indexed_fitness[0][0]] = float('inf')
            distances[indexed_fitness[-1][0]] = float('inf')
            for i in range(1, num_individuals - 1):
                idx = indexed_fitness[i][0]
                next_val = indexed_fitness[i + 1][1]
                prev_val = indexed_fitness[i - 1][1]
                distances[idx] += (next_val - prev_val) / (max_val - min_val)
        return distances

    def tournament_selection(self, population, fitness_values, k=2):
        selected = []
        for _ in range(len(population)):
            contestants = random.sample(range(len(population)), k)
            best_contestant = contestants[0]
            for contestant in contestants[1:]:
                if self.dominates(fitness_values[contestant], fitness_values[best_contestant]):
                    best_contestant = contestant
                elif not self.dominates(fitness_values[best_contestant], fitness_values[contestant]):
                    if hasattr(self, 'crowding_distances'):
                        if self.crowding_distances[contestant] > self.crowding_distances[best_contestant]:
                            best_contestant = contestant
            selected.append(copy.deepcopy(population[best_contestant]))
        return selected

    def crossover(self, parent1, parent2):
        if random.random() > self.crossover_rate:
            return parent1, parent2
        size = len(parent1)
        cx1, cx2 = sorted(random.sample(range(size), 2))
        child1 = [None] * size
        child2 = [None] * size
        child1[cx1:cx2] = [copy.deepcopy(g) for g in parent2[cx1:cx2]]
        child2[cx1:cx2] = [copy.deepcopy(g) for g in parent1[cx1:cx2]]
        mapping1 = {}
        mapping2 = {}
        for i in range(cx1, cx2):
            group_id1 = parent1[i][0].group_id
            group_id2 = parent2[i][0].group_id
            if group_id1 not in [g[0].group_id for g in child1[cx1:cx2]]:
                mapping1[group_id2] = group_id1
            if group_id2 not in [g[0].group_id for g in child2[cx1:cx2]]:
                mapping2[group_id1] = group_id2

        for i in list(range(0, cx1)) + list(range(cx2, size)):
            group_id = parent1[i][0].group_id
            while group_id in mapping1:
                group_id = mapping1[group_id]
            for group in parent1 + parent2:
                if group[0].group_id == group_id:
                    child1[i] = copy.deepcopy(group)
                    break

        for i in list(range(0, cx1)) + list(range(cx2, size)):
            group_id = parent2[i][0].group_id
            while group_id in mapping2:
                group_id = mapping2[group_id]
            for group in parent1 + parent2:
                if group[0].group_id == group_id:
                    child2[i] = copy.deepcopy(group)
                    break

        return child1, child2

    def mutate(self, individual):
        if random.random() > self.mutation_rate:
            return individual
        size = len(individual)
        idx1, idx2 = random.sample(range(size), 2)
        individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
        return individual

    def select_best_by_weighted_sum(self, individuals, fitness_values):
        if not individuals or not fitness_values:
            return None, None, None
        best_idx = None
        best_weighted_sum = float('inf')
        best_fitness = None
        for i, (individual, fitness) in enumerate(zip(individuals, fitness_values)):
            weighted_sum = self.weight1 * fitness[0] + self.weight2 * fitness[1]
            if weighted_sum < best_weighted_sum:
                best_weighted_sum = weighted_sum
                best_idx = i
                best_fitness = fitness
        return best_idx, best_fitness, best_weighted_sum

    # ------------------------------------ 修改后的 run 方法（增加记录 a_partial, c, b）------------------------------------
    def run(self):
        start_time = time.time()
        no_improve_count = 0

        for gen in range(self.max_gen):
            fitness_values = []
            hold_states = []
            partial_loading_counts = []
            stability_violations_list = []
            unloading_reshuffle_list = []
            weighted_sums = []

            for individual in self.population:
                fitness, hold, a_partial, c, b, weighted_sum = self.evaluate_fitness(individual)
                fitness_values.append(fitness)
                hold_states.append(hold)
                partial_loading_counts.append(a_partial)
                stability_violations_list.append(c)
                unloading_reshuffle_list.append(b)
                weighted_sums.append(weighted_sum)

            fronts = self.fast_non_dominated_sort(self.population, fitness_values)

            self.crowding_distances = [0] * len(self.population)
            for front in fronts:
                if len(front) > 0:
                    front_distances = self.crowding_distance(front, fitness_values)
                    for i, idx in enumerate(front):
                        self.crowding_distances[idx] = front_distances[i]

            if fronts and fronts[0]:
                pareto_front = [self.population[i] for i in fronts[0]]
                pareto_fitness = [fitness_values[i] for i in fronts[0]]
                pareto_weighted_sums = [weighted_sums[i] for i in fronts[0]]

                self.best_individuals = pareto_front
                self.fitness_history.append(pareto_fitness)

                best_pareto_idx, best_pareto_fitness, best_pareto_weighted_sum = \
                    self.select_best_by_weighted_sum(pareto_front, pareto_fitness)

                if best_pareto_weighted_sum < self.global_best_weighted_sum:
                    self.global_best_weighted_sum = best_pareto_weighted_sum
                    self.global_best_individual = copy.deepcopy(pareto_front[best_pareto_idx])
                    self.global_best_fitness = best_pareto_fitness
                    self.global_best_gen = gen + 1

                    # 记录对应个体的 a, c, b 及 hold
                    best_idx_in_front = fronts[0][best_pareto_idx]
                    self.global_best_hold = hold_states[best_idx_in_front]
                    self.global_best_a = partial_loading_counts[best_idx_in_front]
                    self.global_best_c = stability_violations_list[best_idx_in_front]
                    self.global_best_b = unloading_reshuffle_list[best_idx_in_front]

                best_fitness1 = min(f[0] for f in pareto_fitness)
                best_fitness2 = min(f[1] for f in pareto_fitness)
                best_weighted_sum = min(pareto_weighted_sums)

                self.gen_fitness1_history.append(best_fitness1)
                self.gen_fitness2_history.append(best_fitness2)
                self.gen_weighted_sum_history.append(best_weighted_sum)

                print(f"Generation {gen+1}/{self.max_gen}: Pareto size={len(fronts[0])}, "
                      f"f1={best_fitness1:.2f}, f2={best_fitness2:.2f}, ws={best_weighted_sum:.2f}")
            else:
                best_fitness1 = min(f[0] for f in fitness_values)
                best_fitness2 = min(f[1] for f in fitness_values)
                best_weighted_sum = min(weighted_sums)

                self.gen_fitness1_history.append(best_fitness1)
                self.gen_fitness2_history.append(best_fitness2)
                self.gen_weighted_sum_history.append(best_weighted_sum)

                print(f"Generation {gen+1}/{self.max_gen}: No front, "
                      f"f1={best_fitness1:.2f}, f2={best_fitness2:.2f}, ws={best_weighted_sum:.2f}")

            # 终止判断
            if gen > 0 and len(self.gen_weighted_sum_history) > 1:
                lookback = min(10, len(self.gen_weighted_sum_history))
                if lookback > 1:
                    current_best = min(self.gen_weighted_sum_history[-lookback:])
                    previous_best = min(self.gen_weighted_sum_history[-lookback-1:-1])
                    if abs(current_best - previous_best) < 1e-6:
                        no_improve_count += 1
                    else:
                        no_improve_count = 0
                    if no_improve_count >= self.no_improve_gen:
                        print(f"Early stop at gen {gen+1} (no improvement)")
                        break

            # 选择、交叉、变异
            selected_population = self.tournament_selection(self.population, fitness_values)
            new_population = []
            for i in range(0, self.pop_size, 2):
                parent1 = selected_population[i]
                parent2 = selected_population[i+1] if i+1 < self.pop_size else selected_population[0]
                child1, child2 = self.crossover(parent1, parent2)
                new_population.append(child1)
                if len(new_population) < self.pop_size:
                    new_population.append(child2)
            for i in range(self.pop_size):
                new_population[i] = self.mutate(new_population[i])
            self.population = new_population

        # 最终选择
        if self.global_best_individual is not None:
            best_individual = self.global_best_individual
            best_hold = self.global_best_hold
            self.selected_solution_info = {
                'selection_method': 'global_best_weighted_sum',
                'weighted_sum': self.global_best_weighted_sum,
                'fitness1': self.global_best_fitness[0],
                'fitness2': self.global_best_fitness[1],
                'weight1': self.weight1,
                'weight2': self.weight2,
                'generation_found': self.global_best_gen,
                'a_partial': self.global_best_a,
                'c': self.global_best_c,
                'b': self.global_best_b,
                'weight_term': -(best_hold.calculate_metrics()['total_weight']) / 1000,
                'moment_term': best_hold.calculate_metrics()['total_moment'] / 10000
            }
            print(f"Global best found at gen {self.global_best_gen}, ws={self.global_best_weighted_sum:.2f}")
        else:
            # 后备：取最后一代加权和最小
            fitness_values = []
            hold_states = []
            weighted_sums = []
            for ind in self.population:
                f, h, a_partial, c, b, ws = self.evaluate_fitness(ind)
                fitness_values.append(f)
                hold_states.append(h)
                weighted_sums.append(ws)
            best_idx = np.argmin(weighted_sums)
            best_individual = self.population[best_idx]
            best_hold = hold_states[best_idx]
            # 重新获取 a, c, b（或从列表中取，但这里重新计算简便）
            _, _, a_partial, c, b, ws = self.evaluate_fitness(best_individual)
            self.selected_solution_info = {
                'selection_method': 'last_generation_best',
                'weighted_sum': weighted_sums[best_idx],
                'fitness1': fitness_values[best_idx][0],
                'fitness2': fitness_values[best_idx][1],
                'weight1': self.weight1,
                'weight2': self.weight2,
                'generation_found': self.max_gen,
                'a_partial': a_partial,
                'c': c,
                'b': b,
                'weight_term': -(best_hold.calculate_metrics()['total_weight']) / 1000,
                'moment_term': best_hold.calculate_metrics()['total_moment'] / 10000
            }
        print(f"Optimization completed in {time.time()-start_time:.2f}s")

        return best_individual, best_hold

    def plot_fitness_trend(self, filename_prefix='fitness_trend'):
        if not self.gen_fitness1_history:
            print("No history to plot")
            return
        gens = list(range(1, len(self.gen_fitness1_history)+1))
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18,5))
        ax1.plot(gens, self.gen_fitness1_history, 'b-o', markersize=3)
        ax1.set_xlabel('Generation')
        ax1.set_ylabel('Fitness1')
        ax1.set_title('Fitness1 Trend')
        ax1.grid(alpha=0.3)
        ax2.plot(gens, self.gen_fitness2_history, 'g-s', markersize=3)
        ax2.set_xlabel('Generation')
        ax2.set_ylabel('Fitness2')
        ax2.set_title('Fitness2 Trend')
        ax2.grid(alpha=0.3)
        ax3.plot(gens, self.gen_weighted_sum_history, 'm-^', markersize=3)
        ax3.set_xlabel('Generation')
        ax3.set_ylabel('Weighted Sum')
        ax3.set_title('Weighted Sum Trend')
        ax3.grid(alpha=0.3)
        plt.tight_layout()
        if filename_prefix:
            plt.savefig(f"{filename_prefix}.png", dpi=300)
        plt.show()


# ==============================
# 数据加载
# ==============================
def load_cargo_data(file_path):
    df = pd.read_excel(file_path)
    cargos = []
    for _, row in df.iterrows():
        cargo = Cargo(
            id=row['货物编号'],
            owner_id=row['货主编号'],
            cargo_type=row['钢材类型'],
            length=row['长度（m）'],
            width=row['宽度（m）'],
            height=row['高度（m）'],
            weight=row['重量（kg）'],
            quantity=row['数量（个）'],
            port_num=row['目的港口序号']
        )
        cargos.append(cargo)
    return cargos


# ==============================
# 结果输出（含卸货模拟）
# ==============================
def print_results(hold, nsga=None):
    print("\n" + "="*60)
    print("装载结果概要")
    print("="*60)
    print(f"装载货物总数: {len(hold.loaded_cargos)}")
    print(f"装载失败货物数: {len(hold.failed_cargos)}")

    metrics = hold.calculate_metrics()
    print(f"\n总重量: {metrics['total_weight']/1000:.2f} 吨 (最大: {hold.max_weight/1000:.2f} 吨)")
    print(f"载重效率: {metrics['weight_efficiency']:.2f}%")
    print(f"底面积利用率: {metrics['area_efficiency']:.2f}%")
    print(f"总力矩: {metrics['total_moment']/1000000:.2f} 百万kgm")
    print(f"装载倒垛次数: {metrics['reshuffle_count']}")

    if nsga and hasattr(nsga, 'selected_solution_info'):
        info = nsga.selected_solution_info
        print("\n优化算法信息:")
        print(f" 选择方法: {info['selection_method']}")
        print(f" 发现代数: 第{info.get('generation_found','N/A')}代")
        print(f" 权重: w1={info['weight1']}, w2={info['weight2']}")
        print(f" 最终加权和: {info['weighted_sum']:.2f}")
        print(f" 最终fitness1: {info['fitness1']:.2f} "
              f"(重量项={info.get('weight_term',0):.2f}, 部分装载{info.get('a_partial',0)}*100, "
              f"卸货稳性违规{info.get('c',0)}*10)")
        print(f" 最终fitness2: {info['fitness2']:.2f} "
              f"(力矩项={info.get('moment_term',0):.2f}, 卸货倒垛{info.get('b',0)}*1)")

    print("\n装载失败的货物:")
    if hold.failed_cargos:
        for cargo, reason in hold.failed_cargos:
            print(f" 货物 {cargo.id} ({cargo.cargo_type}): {reason}")
    else:
        print(" 无")

    # 装载顺序详细输出（按装载序号分组）
    loaded_sorted = sorted(hold.loaded_cargos, key=lambda c: c.loading_order)
    order_groups = {}
    for cargo in loaded_sorted:
        order_groups.setdefault(cargo.loading_order, []).append(cargo)

    print("\n" + "="*60)
    print("装载顺序明细")
    print("="*60)
    for order in sorted(order_groups.keys()):
        cargos_in = order_groups[order]
        print(f"装载序号 {order}: {len(cargos_in)} 个货物")
        for c in cargos_in:
            rot = "旋转" if c.rotation else "正常"
            pt = "平衡" if c.used_balance_point else "普通"
            print(f" 货物{c.id} ({c.cargo_type}) 任务ID:{c.task_id} "
                  f"位置({c.position[0]:.2f},{c.position[1]:.2f},{c.position[2]:.2f}) "
                  f"尺寸:{c.length:.2f}x{c.width:.2f}x{c.height:.2f}m 重量:{c.weight:.0f}kg {rot} {pt}")

    # ========== 卸货模拟及输出 ==========
    print("\n" + "="*60)
    print("卸货过程模拟")
    print("="*60)
    port_moments, port_reshuffle, unloading_log, stability_violations = hold.simulate_unloading()

    # 1. 卸货顺序（完整列表）
    print("\n【卸货顺序】")
    print(f"{'序号':<6} {'目的港':<6} {'货物ID':<10} {'装载顺序':<8} {'位置(x,y,z)':<25} {'力矩(roll/pitch)':<30}")
    for i, cargo in enumerate(hold.generate_unloading_sequence()):
        pos = f"({cargo.position[0]:.2f},{cargo.position[1]:.2f},{cargo.position[2]:.2f})"
        print(f"{i+1:<6} {cargo.port_num:<6} {cargo.id:<10} {cargo.loading_order:<8} {pos:<25} "
              f"{abs(cargo.roll_moment_after):.1f}/{abs(cargo.pitch_moment_after):.1f}")

    # 2. 各港口卸货完毕后船舶力矩
    print("\n【各港口卸货完毕后船舶力矩】")
    print(f"{'目的港':<8} {'横向力矩 (kg·m)':<25} {'纵向力矩 (kg·m)':<25}")
    for port in sorted(port_moments.keys()):
        roll, pitch = port_moments[port]
        print(f"{port:<8} {roll:<25.2f} {pitch:<25.2f}")

    # 3. 各港口卸货引起的倒垛次数
    print("\n【各港口卸货倒垛次数】")
    print(f"{'目的港':<8} {'倒垛次数':<12}")
    for port in sorted(port_reshuffle.keys()):
        print(f"{port:<8} {port_reshuffle[port]:<12}")

    # 4. 完整卸货步骤明细
    print("\n【卸货步骤明细】")
    print(f"{'步序':<6} {'目的港':<6} {'货物ID':<10} {'横向力矩(卸后)':<20} {'纵向力矩(卸后)':<20} {'本步倒垛数':<10}")
    for i, log in enumerate(unloading_log):
        print(f"{i+1:<6} {log['port']:<6} {log['cargo_id']:<10} "
              f"{log['roll_moment_after']:<20.2f} {log['pitch_moment_after']:<20.2f} "
              f"{log['reshuffle_this_step']:<10}")

    # 可选：绘制卸货力矩趋势图
    _plot_unloading_moment_trend(unloading_log, hold)


def _plot_unloading_moment_trend(unloading_log, hold):
    """绘制卸货过程中力矩变化曲线（英文标题，kN·m单位，坐标轴从0开始，背景按港口分段，y轴上限固定为警戒线的1.2倍）"""
    import matplotlib.pyplot as plt
    import numpy as np

    steps = list(range(1, len(unloading_log) + 1))
    # 单位转换：kg·m -> kN·m (乘以 9.80665/1000)
    conv = 9.80665 / 1000.0
    roll_vals = [log['roll_moment_after'] * conv for log in unloading_log]
    pitch_vals = [log['pitch_moment_after'] * conv for log in unloading_log]
    max_roll = hold.max_roll_moment * conv
    max_pitch = hold.max_pitch_moment * conv

    # 统计每个港口对应的步骤范围
    port_ranges = {}
    for idx, log in enumerate(unloading_log, start=1):
        port = log['port']
        if port not in port_ranges:
            port_ranges[port] = {'start': idx, 'end': idx}
        else:
            port_ranges[port]['end'] = idx
    ports = sorted(port_ranges.keys())

    # 为每个港口分配背景色
    port_colors = ['#ffcccc', '#ccffcc', '#ccccff', '#ffffcc', '#ffccff', '#ccffff']
    color_map = {p: port_colors[i % len(port_colors)] for i, p in enumerate(ports)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：横向力矩
    ax1.plot(steps, roll_vals, 'r-', linewidth=1.5, label='Ship moment')
    ax1.axhline(y=max_roll, color='r', linestyle='--', linewidth=2, label='Max ship moment')
    for port in ports:
        rng = port_ranges[port]
        ax1.axvspan(rng['start'] - 0.5, rng['end'] + 0.5,
                    alpha=0.2, color=color_map[port])
    ax1.set_xlim(0, len(steps))
    # y轴上限固定为警戒线的1.2倍，确保警戒线始终可见
    ax1.set_ylim(0, max_roll * 1.2)
    ax1.set_xlabel('Unloading step')
    ax1.set_ylabel('Moment (kN·m)')
    ax1.set_title('Ship transverse moment variation during unloading')
    ax1.legend(loc='best')
    ax1.grid(alpha=0.3)

    # 右图：纵向力矩
    ax2.plot(steps, pitch_vals, 'b-', linewidth=1.5, label='Ship moment')
    ax2.axhline(y=max_pitch, color='b', linestyle='--', linewidth=2, label='Max ship moment')
    for port in ports:
        rng = port_ranges[port]
        ax2.axvspan(rng['start'] - 0.5, rng['end'] + 0.5,
                    alpha=0.2, color=color_map[port])
    ax2.set_xlim(0, len(steps))
    ax2.set_ylim(0, max_pitch * 1.2)
    ax2.set_xlabel('Unloading step')
    ax2.set_ylabel('Moment (kN·m)')
    ax2.set_title('Ship longitudinal moment variation during unloading')
    ax2.legend(loc='best')
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('unloading_moment_trend.png', dpi=300)
    plt.show()


# ==============================
# 主函数
# ==============================
def main():
    # 加载货物数据
    cargos = load_cargo_data(DATA_PATH)

    # 创建货舱
    hold = Hold()

    # NSGA-II 参数设置（可根据需要调整权重）
    nsga = NSGAII(cargos, hold, pop_size=30, max_gen=300, no_improve_gen=250,
                  weight1=1.0, weight2=1.0)

    # 运行优化
    best_individual, best_hold = nsga.run()

    # 打印结果（包含卸货模拟）
    print_results(best_hold, nsga)

    # 验证装载重叠
    print("\n" + "="*60)
    print("装载验证")
    errors = best_hold.verify_loading()
    if errors:
        print(f"发现 {len(errors)} 处重叠:")
        for i, (c1, c2) in enumerate(errors[:10]):
            print(f"  {i+1}. 货物{c1.id} 与 货物{c2.id} 重叠")
        if i == 9 and len(errors) > 10:
            print(f"  ... 剩余 {len(errors)-10} 处未显示")
    else:
        print("验证通过：无重叠")

    # 绘制装载图
    best_hold.plot_loading('cargo_loading_detailed.png')

    # 绘制适应度趋势
    nsga.plot_fitness_trend('fitness_trend_detailed')

    # 绘制帕累托前沿
    if len(nsga.fitness_history) > 0 and len(nsga.fitness_history[-1]) > 1:
        plt.figure(figsize=(10,6))
        last_front = nsga.fitness_history[-1]
        f1 = [f[0] for f in last_front]
        f2 = [f[1] for f in last_front]
        plt.scatter(f1, f2, c='blue', s=30, alpha=0.5, label='Pareto前沿')
        if hasattr(nsga, 'selected_solution_info'):
            sf1 = nsga.selected_solution_info['fitness1']
            sf2 = nsga.selected_solution_info['fitness2']
            plt.scatter([sf1], [sf2], c='red', s=100, marker='*',
                        label=f'最终选择 (ws={nsga.selected_solution_info["weighted_sum"]:.2f})')
        plt.xlabel('Fitness1')
        plt.ylabel('Fitness2')
        plt.title(f'NSGA-II Pareto Front (w1={nsga.weight1}, w2={nsga.weight2})')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.savefig('pareto_front_detailed.png', dpi=300)
        plt.show()


if __name__ == "__main__":
    main()