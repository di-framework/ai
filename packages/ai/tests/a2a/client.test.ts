import { describe, expect, it } from 'bun:test';
import {
  type A2AAgentExecutor,
  A2AClient,
  A2ATaskStore,
  AGENT_CARD_WELL_KNOWN_PATH,
  AgentCardHelper,
  createA2AHttpHandler,
  createTextMessage,
} from '../../src/a2a/index.ts';
import { isAiError } from '../../src/model/errors.ts';

describe('A2AClient', () => {
  const card = AgentCardHelper.create({
    name: 'EchoAgent',
    description: 'Echoes input back',
    version: '1.0.0',
    a2a: { url: 'http://localhost/a2a/rpc' },
    skills: [{ id: 'echo.skill', description: 'Echo back' }],
  });

  const executor: A2AAgentExecutor = {
    async execute(_task, message, _ctx) {
      const text = (message.parts[0] as { text: string }).text;
      return {
        status: { state: 'completed' },
        messages: [createTextMessage(`Echo: ${text}`, 'agent')],
      };
    },
  };

  const handler = createA2AHttpHandler({ card, executor });

  const customFetch = async (input: string | URL, init?: RequestInit): Promise<Response> => {
    const urlStr = typeof input === 'string' ? input : input.toString();
    return handler(new Request(urlStr, init));
  };

  it('fetches agent card and discovers JSON-RPC interface', async () => {
    const client = A2AClient.of('http://localhost', {
      fetch: customFetch,
      headers: new Headers({ 'X-Custom': 'val' }),
    });

    const discoveredCard = await client.getCard();
    expect(discoveredCard.name).toBe('EchoAgent');
    expect(discoveredCard.skills.length).toBe(1);

    const url = await client.discoverEndpoint();
    expect(url).toBe('http://localhost/a2a/rpc');
  });

  it('supports array headers and function headers', async () => {
    const client = A2AClient.create({
      baseUrl: 'http://localhost',
      fetch: customFetch,
      headers: async () => [['X-Key', 'Value']],
    });

    const res = await client.send({
      message: 'Array headers test',
    });
    expect(res.task?.status.state).toBe('completed');
  });

  it('sends a message and receives the completed task', async () => {
    const client = A2AClient.create({
      baseUrl: 'http://localhost',
      fetch: customFetch,
    });

    const res = await client.send({
      skill: 'echo.skill',
      message: 'Ping!',
      metadata: { traceId: 'tr-123' },
    });

    expect(res.task).toBeDefined();
    expect(res.task?.status.state).toBe('completed');
    const msg = res.task?.history?.[1]?.parts[0] as { text: string } | undefined;
    expect(msg?.text).toBe('Echo: Ping!');
  });

  it('sendAndWait completes a task with polling if needed', async () => {
    const taskStore = A2ATaskStore.create();
    const workingExecutor: A2AAgentExecutor = {
      async execute(task, _msg, _ctx) {
        // Complete the task in the background after 20ms
        setTimeout(() => {
          taskStore.updateStatus(
            task.id,
            'completed',
            createTextMessage('Background done', 'agent'),
          );
        }, 20);
        return { status: { state: 'working' } };
      },
    };

    const workingHandler = createA2AHttpHandler({ card, executor: workingExecutor, taskStore });

    const client = A2AClient.create({
      baseUrl: 'http://localhost',
      fetch: async (input: string | URL, init?: RequestInit) => {
        return workingHandler(
          new Request(typeof input === 'string' ? input : input.toString(), init),
        );
      },
    });

    const task = await client.sendAndWait({
      message: 'Run background',
      pollIntervalMs: 10,
    });

    expect(task.status.state).toBe('completed');
  });

  it('fails with clear AiError on protocol version mismatch', async () => {
    const badCard = {
      ...card,
      supported_interfaces: [
        {
          transport: 'HTTP' as const,
          url: 'http://localhost/a2a/rpc',
          protocol_version: '2.0',
          protocol_binding: 'JSONRPC' as const,
        },
      ],
    };

    const badHandler = createA2AHttpHandler({ card: badCard, executor });

    const client = A2AClient.create({
      baseUrl: 'http://localhost',
      fetch: async (input: string | URL, init?: RequestInit) => {
        return badHandler(new Request(typeof input === 'string' ? input : input.toString(), init));
      },
    });

    expect(client.send({ message: 'Hello' })).rejects.toThrow();
  });

  it('lists and cancels tasks', async () => {
    const client = A2AClient.create({
      baseUrl: 'http://localhost',
      fetch: customFetch,
    });

    const sendRes = await client.send({ message: 'Task to cancel' });
    expect(sendRes.task).toBeDefined();

    const fetchedTask = await client.getTask(sendRes.task?.id ?? '', { history: true });
    expect(fetchedTask.id).toBe(sendRes.task?.id ?? '');

    const list = await client.listTasks({ limit: 10 });
    expect(list.tasks.length).toBeGreaterThan(0);

    const canceled = await client.cancel(sendRes.task?.id ?? '', 'User cancel');
    expect(canceled.id).toBe(sendRes.task?.id ?? '');
  });

  it('normalizes task with artifacts, name, description, mimeType, uri, and parts', async () => {
    const artExecutor: A2AAgentExecutor = {
      async execute(_task, _msg, _ctx) {
        return {
          status: { state: 'completed' },
          artifacts: [
            {
              artifactId: 'art-1',
              name: 'Artifact 1',
              description: 'Sample description',
              mimeType: 'text/plain',
              uri: 'file:///tmp/art1.txt',
              parts: [{ kind: 'text', text: 'Hello Artifact' }],
            },
          ],
        };
      },
    };

    const artHandler = createA2AHttpHandler({ card, executor: artExecutor });
    const client = A2AClient.create({
      baseUrl: 'http://localhost',
      fetch: async (input: string | URL, init?: RequestInit) => {
        return artHandler(new Request(typeof input === 'string' ? input : input.toString(), init));
      },
    });

    const res = await client.send({ message: 'Generate artifact' });
    expect(res.task?.artifacts?.[0]?.artifactId).toBe('art-1');
    expect(res.task?.artifacts?.[0]?.name).toBe('Artifact 1');
    expect(res.task?.artifacts?.[0]?.description).toBe('Sample description');
    expect(res.task?.artifacts?.[0]?.mimeType).toBe('text/plain');
    expect(res.task?.artifacts?.[0]?.uri).toBe('file:///tmp/art1.txt');
    expect(res.task?.artifacts?.[0]?.parts?.length).toBe(1);
  });

  describe('against a stubbed transport', () => {
    interface RpcCall {
      readonly url: string;
      readonly method: string;
      readonly params: Record<string, unknown>;
    }

    /** Fetch stub answering every JSON-RPC POST with `respond(call)` as the `result`. */
    const rpcStub = (respond: (call: RpcCall) => unknown) => {
      const calls: RpcCall[] = [];
      const fetch = async (input: string | URL, init?: RequestInit): Promise<Response> => {
        const body = JSON.parse(String(init?.body)) as {
          id: string;
          method: string;
          params: Record<string, unknown>;
        };
        const call: RpcCall = { url: String(input), method: body.method, params: body.params };
        calls.push(call);
        return Response.json({ jsonrpc: '2.0', id: body.id, result: respond(call) });
      };
      return { calls, fetch };
    };

    const cardFetch =
      (rawCard: unknown, urls: string[] = []) =>
      async (input: string | URL): Promise<Response> => {
        urls.push(String(input));
        return Response.json(rawCard);
      };

    const catchError = async (promise: Promise<unknown>): Promise<unknown> => {
      try {
        await promise;
      } catch (err) {
        return err;
      }
      return undefined;
    };

    it('strips trailing slashes from the base URL before requesting the card', async () => {
      const urls: string[] = [];
      const client = A2AClient.of('http://localhost///', { fetch: cardFetch(card, urls) });

      await client.getCard();

      expect(urls).toEqual([`http://localhost${AGENT_CARD_WELL_KNOWN_PATH}`]);
    });

    it('throws an AiError carrying the HTTP status when the card cannot be fetched', async () => {
      const client = A2AClient.of('http://localhost', {
        fetch: async () => new Response('down', { status: 503, statusText: 'Service Unavailable' }),
      });

      const err = await catchError(client.getCard());

      expect(isAiError(err)).toBe(true);
      if (isAiError(err)) {
        expect(err.code).toBe('invalid-request');
        expect(err.details.status).toBe(503);
        expect(err.message).toBe(
          `Failed to fetch Agent Card from http://localhost${AGENT_CARD_WELL_KNOWN_PATH}: HTTP 503 Service Unavailable`,
        );
      }
    });

    it('resolves relative interface URLs from a fetched card against the base URL', async () => {
      const withUrl = (url: string) => ({
        ...card,
        supported_interfaces: [{ url, protocol_version: '1.0', protocol_binding: 'JSONRPC' }],
      });

      const slashed = A2AClient.of('http://localhost', { fetch: cardFetch(withUrl('/a2a/rpc')) });
      await slashed.getCard();
      expect(await slashed.discoverEndpoint()).toBe('http://localhost/a2a/rpc');

      const bare = A2AClient.of('http://localhost', { fetch: cardFetch(withUrl('a2a/rpc')) });
      await bare.getCard();
      expect(await bare.discoverEndpoint()).toBe('http://localhost/a2a/rpc');
    });

    it('resolves relative interface URLs from a pre-supplied card', async () => {
      const withUrl = (url: string) => ({
        ...card,
        supported_interfaces: [
          { url, protocol_version: '1.0', protocol_binding: 'JSONRPC' as const },
        ],
      });

      const slashed = A2AClient.of('http://localhost', { card: withUrl('/rpc') });
      expect(await slashed.discoverEndpoint()).toBe('http://localhost/rpc');

      const bare = A2AClient.of('http://localhost', { card: withUrl('rpc') });
      expect(await bare.discoverEndpoint()).toBe('http://localhost/rpc');
    });

    it('falls back to the base URL when the card advertises no interface', async () => {
      const stub = rpcStub(() => ({ tasks: [] }));
      const client = A2AClient.of('http://localhost/', {
        card: { ...card, supported_interfaces: [] },
        fetch: stub.fetch,
      });

      expect(await client.discoverEndpoint()).toBe('http://localhost');
      expect(await client.listTasks()).toEqual({ tasks: [] });
      expect(stub.calls.map((c) => c.url)).toEqual(['http://localhost']);
    });

    it('surfaces JSON-RPC error responses as AiErrors with the error as cause', async () => {
      const rpcError = { code: -32601, message: "Method 'GetTask' not found" };
      const client = A2AClient.of('http://localhost', {
        rpcUrl: 'http://localhost/rpc',
        fetch: async () => Response.json({ jsonrpc: '2.0', id: 'x', error: rpcError }),
      });

      const err = await catchError(client.getTask('t-1'));

      expect(isAiError(err)).toBe(true);
      if (isAiError(err)) {
        expect(err.code).toBe('invalid-request');
        expect(err.message).toBe("A2A JSON-RPC Error [-32601]: Method 'GetTask' not found");
        expect(err.details.cause).toEqual(rpcError);
      }
    });

    it('sends a prebuilt A2AMessage unchanged and returns a direct message reply', async () => {
      const reply = createTextMessage('pong', 'agent');
      const stub = rpcStub(() => ({ message: reply }));
      const client = A2AClient.of('http://localhost', {
        rpcUrl: 'http://localhost/rpc',
        fetch: stub.fetch,
      });
      const message = {
        role: 'user' as const,
        parts: [{ kind: 'text' as const, text: 'ping' }],
        messageId: 'm-1',
      };

      const res = await client.send({ message, taskId: 't-9', contextId: 'c-9' });

      expect(res).toEqual({ message: reply });
      expect(stub.calls).toEqual([
        {
          url: 'http://localhost/rpc',
          method: 'SendMessage',
          params: { message, taskId: 't-9', contextId: 'c-9' },
        },
      ]);
    });

    it('accepts GetTask and CancelTask results that are bare task objects', async () => {
      const stub = rpcStub((call) => ({
        id: call.params.taskId,
        status: { state: call.method === 'CancelTask' ? 'canceled' : 'working' },
      }));
      const client = A2AClient.of('http://localhost', {
        rpcUrl: 'http://localhost/rpc',
        fetch: stub.fetch,
      });

      const fetched = await client.getTask('t-1');
      expect(fetched).toEqual({
        id: 't-1',
        status: { state: 'working' },
        history: [],
        artifacts: [],
      });

      const canceled = await client.cancel('t-1', 'stop');
      expect(canceled.status.state).toBe('canceled');
      expect(stub.calls[1]?.params).toEqual({ taskId: 't-1', reason: 'stop' });
    });

    it('normalizes sparse tasks with defaults for missing fields', async () => {
      const stub = rpcStub(() => ({
        tasks: [
          {
            history: [{ role: 'system', parts: 'oops' }],
            artifacts: [{}],
          },
        ],
        nextCursor: 'cur-2',
      }));
      const client = A2AClient.of('http://localhost', {
        rpcUrl: 'http://localhost/rpc',
        fetch: stub.fetch,
      });

      const list = await client.listTasks({ limit: 1 });

      expect(list).toEqual({
        tasks: [
          {
            id: 'unknown',
            status: { state: 'submitted' },
            history: [{ role: 'user', parts: [] }],
            artifacts: [{ artifactId: 'artifact' }],
          },
        ],
        nextCursor: 'cur-2',
      });
      expect(stub.calls[0]?.params).toEqual({ limit: 1 });
    });

    it('rejects non-object task payloads from the server', async () => {
      const client = A2AClient.of('http://localhost', {
        rpcUrl: 'http://localhost/rpc',
        fetch: rpcStub((call) => (call.method === 'ListTasks' ? { tasks: ['nope'] } : null)).fetch,
      });

      for (const pending of [client.getTask('t-1'), client.cancel('t-1'), client.listTasks()]) {
        const err = await catchError(pending);
        expect(isAiError(err)).toBe(true);
        expect((err as Error).message).toBe('Invalid task object received from A2A server');
      }
    });

    it('sendAndWait fails when SendMessage returns no task', async () => {
      const stub = rpcStub(() => ({ message: createTextMessage('direct reply', 'agent') }));
      const client = A2AClient.of('http://localhost', {
        rpcUrl: 'http://localhost/rpc',
        fetch: stub.fetch,
      });

      const err = await catchError(client.sendAndWait({ message: 'hi' }));

      expect(isAiError(err)).toBe(true);
      expect((err as Error).message).toBe('SendMessage did not return a task object');
      expect(stub.calls.length).toBe(1);
    });

    it('sendAndWait cancels the remote task when the signal is aborted while waiting', async () => {
      const stub = rpcStub((call) => ({
        task: {
          id: 't-abort',
          status: { state: call.method === 'CancelTask' ? 'canceled' : 'working' },
        },
      }));
      const client = A2AClient.of('http://localhost', {
        rpcUrl: 'http://localhost/rpc',
        fetch: stub.fetch,
      });
      const controller = new AbortController();
      controller.abort();

      const task = await client.sendAndWait({ message: 'slow', signal: controller.signal });

      expect(task.status.state).toBe('canceled');
      expect(stub.calls.map((c) => c.method)).toEqual(['SendMessage', 'CancelTask']);
      expect(stub.calls[1]?.params).toEqual({ taskId: 't-abort', reason: 'Aborted' });
    });

    it('sendAndWait throws a timeout AiError once the deadline has passed', async () => {
      const stub = rpcStub(() => ({ task: { id: 't-slow', status: { state: 'working' } } }));
      const client = A2AClient.of('http://localhost', {
        rpcUrl: 'http://localhost/rpc',
        fetch: stub.fetch,
      });

      // A negative timeout is already exceeded on the first check, without real waiting.
      const err = await catchError(client.sendAndWait({ message: 'slow', timeoutMs: -1 }));

      expect(isAiError(err)).toBe(true);
      if (isAiError(err)) {
        expect(err.code).toBe('timeout');
        expect(err.message).toBe("Timed out waiting for task 't-slow' to complete after -1ms");
      }
      expect(stub.calls.map((c) => c.method)).toEqual(['SendMessage']);
    });

    it('sendAndWait returns immediately for tasks awaiting input or auth', async () => {
      for (const state of ['input-required', 'auth-required']) {
        const stub = rpcStub(() => ({ task: { id: 't-wait', status: { state } } }));
        const client = A2AClient.of('http://localhost', {
          rpcUrl: 'http://localhost/rpc',
          fetch: stub.fetch,
        });

        const task = await client.sendAndWait({ message: 'go' });

        expect(task.status.state).toBe(state as typeof task.status.state);
        expect(stub.calls.length).toBe(1);
      }
    });
  });
});
