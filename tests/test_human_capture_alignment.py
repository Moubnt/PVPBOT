from scripts.audit_human_capture import physical_edge

def test_injected_input_not_human():
    assert physical_edge(dict(injected=True,kind='mouse',message=513)) is None

def test_mouse_forward_and_backward_are_preserved_separately():
    for number in (1,2):
        assert physical_edge(dict(kind='mouse',message=523,data=number<<16)) == (f'mouse_x{number}',True)
        assert physical_edge(dict(kind='mouse',message=524,data=number<<16)) == (f'mouse_x{number}',False)

def test_keyboard_and_mouse_up_are_releases():
    assert physical_edge(dict(kind='keyboard',message=257,vk=32)) == ('vk_32',False)
    assert physical_edge(dict(kind='mouse',message=514)) == ('mouse_left',False)

def test_mouse_motion_is_not_an_attack():
    assert physical_edge(dict(kind='mouse',message=512)) is None
