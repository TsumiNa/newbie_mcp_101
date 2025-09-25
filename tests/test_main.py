from newbie_mcp_101 import main


def test_main_prints_greeting(capsys):
    # Ensure CLI entrypoint emits the expected greeting
    main()
    captured = capsys.readouterr()
    assert captured.out.strip() == "Hello from newbie-mcp-101!"
