"""Stored-Marlin nibble bits; CPU algebra is archived outside runtime."""
CODE_POS = {3: (6,7,8,15),7: (22,23,24,31),2: (2,3,4,11),
            6: (18,19,20,27),1: (28,29,30,5),5: (12,13,14,21),
            0: (0,1,26,9),4: (16,17,10,25)}
SHIFTS = (3,7,1,5,2,6,0,4)
BIT_POSITIONS = tuple(CODE_POS[index] for index in SHIFTS)
