from config import SMALL_SLOT, MEDIUM_SLOT, LARGE_SLOT


def classify_slot(length_mm, width_mm, height_mm):
    obj_dims = sorted(
        [float(length_mm), float(width_mm), float(height_mm)],
        reverse=True
    )

    slot_configs = [
        ("小格口", sorted(SMALL_SLOT, reverse=True)),
        ("中格口", sorted(MEDIUM_SLOT, reverse=True)),
        ("大格口", sorted(LARGE_SLOT, reverse=True)),
    ]

    for slot_name, slot_dims in slot_configs:
        if all(obj <= slot for obj, slot in zip(obj_dims, slot_dims)):
            return slot_name

    return "超出大格口"