from pool48 import choose,T
if __name__=='__main__':
    assert not (T/'trial01/state.pt').exists()
    choose(.8)
    from fit48 import run
    run(True,True)
