GROUPS = {
    'seat': """sofa single_seat_sofa armchair loveseat recliner_chair chaise_lounge dining_chair office_chair
               bar_stool toilet""",
    'bed': 'bed',
    'storage': """nightstand chest_of_drawers shelf sideboard cabinet wall_cabinet armoire tv_stand bookcase dresser
                  display_cabinet locker sink_cabinet storage_bench storage_chest safe jewelry_box tool_box pedal_bin""",
    'appliance': """refrigerator oven microwave dishwasher washing_machine printer coffee_maker toaster electric_fan
                    electric_clock telephone""",
    'screen': 'display picture_frame painting wall_mirror standing_mirror makeup_mirror switch',
    'laptop': 'laptop',
    'desk': 'desk piano',
    'keyboard': 'keyboard',
    'symmetric_long': 'dining_table coffee_table game_table console_table ottoman bench rug floor_mat tray divider stool',
    'handled': 'cup teapot kitchen_pot',
    'labeled': 'aerosol_can bottle spray_bottle soap_dispenser tissue_box book',
    'long_tool': 'toothbrush cap_pen mechanical_pen remote',
    'wall_lamp': 'wall_lamp',
    'faucet': 'faucet',
    'bag': 'backpack suitcase',
    'misc': 'guitar exercise_equipment mouse',
    'no_front': """vase plant small_plant bowl plate table_lamp floor_lamp pillow cushion clothes towel blanket basket
                   bucket""",
}
GROUP_OF = {c: g for g, cats in GROUPS.items() for c in cats.split()}

RULES = {
    'seat': 'The seat opens toward the viewer and the backrest (or the toilet tank) is on the far side, away from the viewer. A side view or a view of the back of the backrest is NOT the front.',
    'bed': 'The foot end of the bed faces the viewer and the headboard is on the far side. A view along the long side or of the back of the headboard is NOT the front.',
    'storage': 'The doors, drawer fronts, handles or open shelves face the viewer. The plain back panel or a narrow side is NOT the front.',
    'appliance': 'The door, control panel, display, dial, blades or opening faces the viewer. The plain back, the cable side or a narrow side is NOT the front.',
    'screen': 'The screen, mirror glass, picture or switch buttons face the viewer. The back cover, stand side or an edge-on view is NOT the front.',
    'laptop': 'The open screen faces the viewer and the keyboard is on the near side. The back of the lid is NOT the front.',
    'desk': 'The side where a person sits (knee space, drawer fronts, piano keys) faces the viewer. The plain back panel or a short end is NOT the front.',
    'keyboard': 'The long edge with the space bar is nearest to the viewer and the keyboard runs left-right across the picture.',
    'symmetric_long': 'One of the LONG sides faces the viewer, so the object runs left-right across the picture. A view of a short end is NOT the front. If the object is round or square, answer Yes.',
    'handled': 'The handle is on the RIGHT side of the picture and the spout, if any, on the left. A view with the handle pointing at or away from the viewer is NOT the front.',
    'labeled': 'The main label, brand name, cover or front of the package faces the viewer; for a book, the front cover or the spine faces the viewer. A narrow side or the back is NOT the front.',
    'long_tool': 'The object runs left-right across the picture with its handle, cap or thicker end on the RIGHT.',
    'wall_lamp': 'The lamp shade or bulb sticks out toward the viewer and the wall mounting plate is on the far side.',
    'faucet': 'The spout points toward the viewer and the handles are visible on the far side or on top.',
    'bag': 'The front panel with pockets or the main face of the bag faces the viewer; shoulder straps or the hinge side are on the far side.',
    'misc': 'The side a person faces when using it faces the viewer (guitar strings, machine console, mouse body pointing away from the viewer with its buttons at the far side).',
    'no_front': 'The most characteristic side of the object faces the viewer.',
}


def group(category):
    return GROUP_OF.get(category, 'no_front')
