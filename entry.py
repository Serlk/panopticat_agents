"""Use with the installed virtualenv, python -I and an absolute entrypoint."""

import os
import sys
from pathlib import Path

os.umask(0o077)
sys.path.insert(0, str(Path(__file__).resolve().parent))
if sys.argv[1:2] == ["service"]:
    import asyncio

    from worker.daemon import main

    asyncio.run(main())
elif sys.argv[1:2] == ["pair"]:
    import asyncio

    from worker.ipc import call

    asyncio.run(
        call(
            "pair",
            {
                "code": sys.argv[2],
                "role": "read" if "--read" in sys.argv else "control",
            },
        )
    )
    print("Paired")
elif sys.argv[1:2] == ["skill-share"]:
    del sys.argv[1]
    from worker.skill_share import main

    main()
elif sys.argv[1:2] == ["skill-review"]:
    del sys.argv[1]
    from worker.skill_review import main

    main()
elif sys.argv[1:2] == ["extension"]:
    del sys.argv[1]
    from worker.lab_factory import main

    main()
elif sys.argv[1:2] == ["plugin-sdk"]:
    del sys.argv[1]
    from worker.lab_plugins import main

    main()
elif sys.argv[1:2] == ["agent"]:
    del sys.argv[1]
    from worker.command import main

    main()
elif sys.argv[1:2] == ["admin"]:
    del sys.argv[1]
    from worker.admin import main

    main()
else:
    from worker.server import build

    build(None).run(transport="stdio")
