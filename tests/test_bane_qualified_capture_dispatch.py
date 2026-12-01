import json


def test_native_bane_request_keeps_existing_owner(tmp_path, monkeypatch):
    from matrix_kinetics.bane import run
    from matrix_kinetics import vrc_cli
    request=tmp_path / "native.xyzin";request.write_text("8\nOH plus methanol\n")
    output=tmp_path / "result.json";seen=[]
    monkeypatch.setattr(vrc_cli, "main", lambda arguments: seen.append(arguments) or 17)
    assert run("B", request, output)==17
    assert seen==[[str(request),str(output)]]


def test_qualified_bane_request_uses_qualified_owner(tmp_path,monkeypatch):
    from matrix_kinetics.bane import run
    from matrix_kinetics import qualified_capture
    request=tmp_path / "request.json";request.write_text(json.dumps(dict(schema="matrix.bane.qualified_capture_request.v1")))
    output=tmp_path / "result.json"
    monkeypatch.setattr(qualified_capture,"run_qualified_capture",lambda path:dict(complete=True,request=str(path)))
    assert run("B",request,output)==0
    assert json.loads(output.read_text())["complete"]
