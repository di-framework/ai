import { describe, expect, it } from 'bun:test';
import {
  type A2AAgentExecutor,
  A2AJsonRpcHandler,
  A2ATaskStore,
  createTextMessage,
  JsonRpcErrorCodes,
} from '../../src/a2a/index.ts';

describe('A2A JSON-RPC Operations', () => {
  it('handles SendMessage and creates a working/completed task via executor', async () => {
    const taskStore = A2ATaskStore.create();

    const mockExecutor: A2AAgentExecutor = {
      async execute(_task, message, _ctx) {
        return {
          status: { state: 'completed' },
          messages: [
            createTextMessage(`Processed: ${(message.parts[0] as { text: string }).text}`, 'agent'),
          ],
          artifacts: [
            {
              artifactId: 'art-1',
              name: 'out.txt',
              parts: [{ kind: 'text', text: 'Result artifact' }],
            },
          ],
        };
      },
    };

    const handler = A2AJsonRpcHandler.create({
      taskStore,
      executor: mockExecutor,
    });

    const response = await handler.handleRequest({
      jsonrpc: '2.0',
      id: 'req-1',
      method: 'SendMessage',
      params: {
        message: createTextMessage('Analyze dataset'),
        contextId: 'ctx-1',
      },
    });

    expect(response.error).toBeUndefined();
    expect(response.id).toBe('req-1');
    const result = response.result as {
      task: { id: string; status: { state: string }; artifacts: unknown[]; history: unknown[] };
    };
    expect(result.task.status.state).toBe('completed');
    expect(result.task.artifacts.length).toBe(1);
    expect(result.task.history.length).toBe(2);
  });

  it('handles GetTask, ListTasks, and CancelTask via JSON-RPC HTTP requests', async () => {
    const taskStore = A2ATaskStore.create();
    taskStore.createTask({
      id: 'task-100',
      contextId: 'ctx-100',
      initialMessage: createTextMessage('Initial msg'),
    });

    const handler = A2AJsonRpcHandler.create({ taskStore });

    // HTTP POST GetTask
    const getReq = new Request('http://localhost/rpc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: '2',
        method: 'GetTask',
        params: { taskId: 'task-100' },
      }),
    });
    const getRes = await handler.handleHttpRequest(getReq);
    expect(getRes.status).toBe(200);
    const getJson = (await getRes.json()) as { result: { task: { id: string } } };
    expect(getJson.result.task.id).toBe('task-100');

    // HTTP POST ListTasks
    const listReq = new Request('http://localhost/rpc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: '3',
        method: 'ListTasks',
        params: { contextId: 'ctx-100' },
      }),
    });
    const listRes = await handler.handleHttpRequest(listReq);
    const listJson = (await listRes.json()) as { result: { tasks: unknown[] } };
    expect(listJson.result.tasks.length).toBe(1);

    // HTTP POST CancelTask
    const cancelReq = new Request('http://localhost/rpc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: '4',
        method: 'CancelTask',
        params: { taskId: 'task-100', reason: 'User requested cancellation' },
      }),
    });
    const cancelRes = await handler.handleHttpRequest(cancelReq);
    const cancelJson = (await cancelRes.json()) as {
      result: { task: { status: { state: string } } };
    };
    expect(cancelJson.result.task.status.state).toBe('canceled');
  });

  it('fails closed with method not found error on unknown methods', async () => {
    const taskStore = A2ATaskStore.create();
    const handler = A2AJsonRpcHandler.create({ taskStore });

    const response = await handler.handleRequest({
      jsonrpc: '2.0',
      id: '5',
      method: 'UnknownMethod',
    });

    expect(response.error).toBeDefined();
    expect(response.error?.code).toBe(JsonRpcErrorCodes.METHOD_NOT_FOUND);
  });

  it('supports long-running working tasks without immediate completion', async () => {
    const taskStore = A2ATaskStore.create();
    // Executor that keeps task in working state
    const workingExecutor: A2AAgentExecutor = {
      async execute(_task, _message, _ctx) {
        return {
          status: { state: 'working' },
        };
      },
    };

    const handler = A2AJsonRpcHandler.create({
      taskStore,
      executor: workingExecutor,
    });

    const response = await handler.handleRequest({
      jsonrpc: '2.0',
      id: '6',
      method: 'SendMessage',
      params: { message: createTextMessage('Long running work') },
    });

    const result = response.result as { task: { status: { state: string } } };
    expect(result.task.status.state).toBe('working');
  });

  it('rejects non-object payloads as invalid requests with a null id', async () => {
    const handler = A2AJsonRpcHandler.create({ taskStore: A2ATaskStore.create() });

    for (const payload of [null, undefined, 'SendMessage', 42]) {
      const response = await handler.handleRequest(payload);
      expect(response).toEqual({
        jsonrpc: '2.0',
        id: null,
        error: {
          code: JsonRpcErrorCodes.INVALID_REQUEST,
          message: 'Invalid JSON-RPC request body',
        },
      });
    }
  });

  it('rejects requests without jsonrpc 2.0 or a string method, echoing the request id', async () => {
    const handler = A2AJsonRpcHandler.create({ taskStore: A2ATaskStore.create() });

    const wrongVersion = await handler.handleRequest({
      jsonrpc: '1.0',
      id: 'v1',
      method: 'GetTask',
    });
    expect(wrongVersion.id).toBe('v1');
    expect(wrongVersion.result).toBeUndefined();
    expect(wrongVersion.error).toEqual({
      code: JsonRpcErrorCodes.INVALID_REQUEST,
      message: "Request must include jsonrpc: '2.0' and method",
    });

    const noMethod = await handler.handleRequest({ jsonrpc: '2.0', method: 7 });
    expect(noMethod.id).toBeNull();
    expect(noMethod.error?.code).toBe(JsonRpcErrorCodes.INVALID_REQUEST);
  });

  it('reports missing required params as JSON-RPC errors without touching the store', async () => {
    const taskStore = A2ATaskStore.create();
    const handler = A2AJsonRpcHandler.create({ taskStore });

    const send = await handler.handleRequest({ jsonrpc: '2.0', id: 1, method: 'SendMessage' });
    expect(send.id).toBe(1);
    expect(send.error?.message).toBe("SendMessage requires 'message'");
    expect(send.error?.code).toBe(JsonRpcErrorCodes.INTERNAL_ERROR);

    const sendNoMessage = await handler.handleRequest({
      jsonrpc: '2.0',
      id: 2,
      method: 'SendMessage',
      params: { contextId: 'ctx' },
    });
    expect(sendNoMessage.error?.message).toBe("SendMessage requires 'message'");

    const get = await handler.handleRequest({
      jsonrpc: '2.0',
      id: 3,
      method: 'GetTask',
      params: {},
    });
    expect(get.error?.message).toBe("GetTask requires 'taskId'");

    const cancel = await handler.handleRequest({ jsonrpc: '2.0', id: 4, method: 'CancelTask' });
    expect(cancel.error?.message).toBe("CancelTask requires 'taskId'");

    expect(taskStore.size()).toBe(0);
  });

  it('reports unknown task ids for SendMessage and GetTask', async () => {
    const taskStore = A2ATaskStore.create();
    const handler = A2AJsonRpcHandler.create({ taskStore });

    const send = await handler.handleRequest({
      jsonrpc: '2.0',
      id: 'a',
      method: 'SendMessage',
      params: { taskId: 'missing', message: createTextMessage('hi') },
    });
    expect(send.result).toBeUndefined();
    expect(send.error?.message).toBe("Task 'missing' not found");

    const get = await handler.handleRequest({
      jsonrpc: '2.0',
      id: 'b',
      method: 'GetTask',
      params: { taskId: 'missing' },
    });
    expect(get.error?.message).toBe("Task 'missing' not found");
    expect(taskStore.size()).toBe(0);
  });

  it('maps task-store AiErrors to INVALID_PARAMS', async () => {
    const handler = A2AJsonRpcHandler.create({ taskStore: A2ATaskStore.create() });

    const response = await handler.handleRequest({
      jsonrpc: '2.0',
      id: 'c',
      method: 'CancelTask',
      params: { taskId: 'missing' },
    });

    expect(response).toEqual({
      jsonrpc: '2.0',
      id: 'c',
      error: {
        code: JsonRpcErrorCodes.INVALID_PARAMS,
        message: "Task 'missing' not found",
      },
    });
  });

  it('refuses new messages for a task in a terminal state and leaves its history unchanged', async () => {
    const taskStore = A2ATaskStore.create();
    const task = taskStore.createTask({ id: 'done-1' });
    taskStore.updateStatus(task.id, 'working');
    taskStore.updateStatus(task.id, 'completed');
    const handler = A2AJsonRpcHandler.create({ taskStore });

    const response = await handler.handleRequest({
      jsonrpc: '2.0',
      id: 'd',
      method: 'SendMessage',
      params: { taskId: 'done-1', message: createTextMessage('one more thing') },
    });

    expect(response.error?.message).toBe(
      "Cannot send message to task 'done-1' in terminal state 'completed'",
    );
    expect(taskStore.getTask('done-1')?.history).toEqual([]);
    expect(taskStore.getTask('done-1')?.status.state).toBe('completed');
  });

  it('cancels the task when the executor fails after the request signal aborted', async () => {
    const taskStore = A2ATaskStore.create();
    const controller = new AbortController();
    const abortingExecutor: A2AAgentExecutor = {
      async execute(_task, _message, _ctx) {
        controller.abort();
        throw new Error('aborted mid-flight');
      },
    };
    const handler = A2AJsonRpcHandler.create({ taskStore, executor: abortingExecutor });

    const response = await handler.handleRequest(
      {
        jsonrpc: '2.0',
        id: 'e',
        method: 'SendMessage',
        params: { message: createTextMessage('work') },
      },
      controller.signal,
    );

    const result = response.result as {
      task: { status: { state: string; message?: { parts: unknown[] } } };
    };
    expect(response.error).toBeUndefined();
    expect(result.task.status.state).toBe('canceled');
    expect(result.task.status.message?.parts).toEqual([
      { kind: 'text', text: 'Task canceled: Operation aborted' },
    ]);
  });

  it('answers non-POST HTTP requests with 405 and an Allow header', async () => {
    const handler = A2AJsonRpcHandler.create({ taskStore: A2ATaskStore.create() });

    const res = await handler.handleHttpRequest(new Request('http://localhost/rpc'));

    expect(res.status).toBe(405);
    expect(res.headers.get('Allow')).toBe('POST');
    expect(res.headers.get('Content-Type')).toBe('application/json');
    expect(await res.json()).toEqual({
      jsonrpc: '2.0',
      id: null,
      error: {
        code: JsonRpcErrorCodes.INVALID_REQUEST,
        message: 'A2A JSON-RPC requests must use HTTP POST',
      },
    });
  });

  it('answers unparseable HTTP bodies with 400 and a parse error', async () => {
    const handler = A2AJsonRpcHandler.create({ taskStore: A2ATaskStore.create() });

    const res = await handler.handleHttpRequest(
      new Request('http://localhost/rpc', { method: 'POST', body: '{not json' }),
    );

    expect(res.status).toBe(400);
    expect(await res.json()).toEqual({
      jsonrpc: '2.0',
      id: null,
      error: { code: JsonRpcErrorCodes.PARSE_ERROR, message: 'Parse error: invalid JSON' },
    });
  });
});
