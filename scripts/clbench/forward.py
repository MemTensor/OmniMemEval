"""TCP loopback in a network-isolated task container -> per-run host UNIX socket."""

import asyncio
import contextlib


async def copy(src, dst):
    while data := await src.read(65536):
        dst.write(data)
        await dst.drain()


async def connection(reader, writer):
    upstream, sink = await asyncio.open_unix_connection("/bridge/llm.sock")
    tasks = [
        asyncio.create_task(copy(reader, sink)),
        asyncio.create_task(copy(upstream, writer)),
    ]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for stream in [writer, sink]:
            stream.close()
            with contextlib.suppress(Exception):
                await stream.wait_closed()


async def main():
    async with await asyncio.start_server(connection, "127.0.0.1", 8010) as server:
        await server.serve_forever()


asyncio.run(main())
