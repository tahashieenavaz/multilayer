def test_multilayer_import_is_alias_of_mlp():
    from multilayer import mlp, multilayer

    assert mlp == multilayer
