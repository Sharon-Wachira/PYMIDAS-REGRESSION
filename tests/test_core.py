from pymidas import echo

def test_echo():
    assert echo("hi") == "hi"
    assert echo(123) == 123
