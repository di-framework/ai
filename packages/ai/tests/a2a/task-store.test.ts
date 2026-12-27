import { describe, expect, it, spyOn } from 'bun:test';
import { A2ATaskStore, createTextMessage } from '../../src/a2a/index.ts';
import { isAiError } from '../../src/model/errors.ts';

describe('A2ATaskStore', () => {
  it('creates tasks in submitted state and generates ids', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask({
      contextId: 'ctx-123',
      metadata: { workId: 'ticket-456' },
      initialMessage: createTextMessage('Hello Agent', 'user'),
    });

    expect(task.id).toMatch(/^task-/);
    expect(task.contextId).toBe('ctx-123');
    expect(task.status.state).toBe('submitted');
    expect(task.history?.length).toBe(1);
    expect(task.metadata?.workId).toBe('ticket-456');
  });

  it('progresses through valid lifecycle states', () => {
    const store = A2ATaskStore.of();
    const task = store.createTask();

    const working = store.updateStatus(task.id, 'working');
    expect(working.status.state).toBe('working');

    const inputReq = store.updateStatus(
      task.id,
      'input-required',
      createTextMessage('Need details', 'agent'),
    );
    expect(inputReq.status.state).toBe('input-required');
    expect(inputReq.status.message?.parts[0]).toEqual({
      kind: 'text',
      text: 'Need details',
    });

    const workingAgain = store.updateStatus(task.id, 'working');
    expect(workingAgain.status.state).toBe('working');

    const completed = store.updateStatus(task.id, 'completed', createTextMessage('Done', 'agent'));
    expect(completed.status.state).toBe('completed');
  });

  it('rejects illegal state transitions with AiError', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask();
    store.updateStatus(task.id, 'working');
    store.updateStatus(task.id, 'completed');

    expect(() => store.updateStatus(task.id, 'working')).toThrow();
    try {
      store.updateStatus(task.id, 'working');
    } catch (err) {
      expect(isAiError(err)).toBe(true);
      if (isAiError(err)) {
        expect(err.code).toBe('invalid-request');
      }
    }
  });

  it('appends messages and artifacts to a task', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask();

    store.appendMessage(task.id, createTextMessage('Question', 'user'));
    store.appendMessage(task.id, createTextMessage('Answer', 'agent'));

    store.appendArtifact(task.id, {
      artifactId: 'art-1',
      name: 'report.txt',
      parts: [{ kind: 'text', text: 'Report content' }],
    });

    const retrieved = store.getTask(task.id);
    expect(retrieved?.history?.length).toBe(2);
    expect(retrieved?.artifacts?.length).toBe(1);
    expect(retrieved?.artifacts?.[0]?.artifactId).toBe('art-1');
  });

  it('lists tasks with filtering and pagination', () => {
    const store = A2ATaskStore.create();
    const t1 = store.createTask({ contextId: 'ctx-1' });
    store.createTask({ contextId: 'ctx-1' });
    const t3 = store.createTask({ contextId: 'ctx-2' });

    store.updateStatus(t1.id, 'working');
    store.updateStatus(t1.id, 'completed');

    const byContext = store.listTasks({ contextId: 'ctx-1' });
    expect(byContext.tasks.length).toBe(2);

    const byState = store.listTasks({ state: 'completed' });
    expect(byState.tasks.length).toBe(1);
    expect(byState.tasks[0]?.id).toBe(t1.id);

    const paged = store.listTasks({ limit: 2 });
    expect(paged.tasks.length).toBe(2);
    expect(paged.nextCursor).toBeDefined();

    const nextPage = store.listTasks({ cursor: paged.nextCursor, limit: 2 });
    expect(nextPage.tasks.length).toBe(1);
    expect(nextPage.tasks[0]?.id).toBe(t3.id);
  });

  it('cancels task on abort signal', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask();
    const controller = new AbortController();

    store.bindAbortSignal(task.id, controller.signal);
    expect(store.getTask(task.id)?.status.state).toBe('submitted');

    controller.abort();
    expect(store.getTask(task.id)?.status.state).toBe('canceled');
  });

  it('bounds retention to maxTasks, supports deleteTask and clear', () => {
    const store = A2ATaskStore.create({ maxTasks: 3 });
    const t1 = store.createTask();
    const t2 = store.createTask();
    store.createTask();
    expect(store.size()).toBe(3);

    const t4 = store.createTask();
    expect(store.size()).toBe(3);
    expect(store.getTask(t1.id)).toBeUndefined();
    expect(store.getTask(t4.id)?.id).toBe(t4.id);

    expect(store.deleteTask(t2.id)).toBe(true);
    expect(store.size()).toBe(2);

    store.clear();
    expect(store.size()).toBe(0);
  });

  it('prunes tasks whose last update is older than ttlMs', () => {
    const nowSpy = spyOn(Date, 'now');
    try {
      nowSpy.mockReturnValue(1_000);
      const store = A2ATaskStore.create({ ttlMs: 100 });
      const controller = new AbortController();
      const removeSpy = spyOn(controller.signal, 'removeEventListener');
      const stale = store.createTask({ id: 'stale' });
      store.bindAbortSignal(stale.id, controller.signal);

      nowSpy.mockReturnValue(1_080);
      const fresh = store.createTask({ id: 'fresh' });
      expect(store.getTask(stale.id)?.id).toBe('stale');

      nowSpy.mockReturnValue(1_150);
      expect(store.getTask(stale.id)).toBeUndefined();
      expect(store.getTask(fresh.id)?.id).toBe('fresh');
      expect(store.size()).toBe(1);
      // The pruned task's abort listener is detached.
      expect(removeSpy).toHaveBeenCalledTimes(1);
    } finally {
      nowSpy.mockRestore();
    }
  });

  it('evicts the oldest terminal task before any active task when full', () => {
    const store = A2ATaskStore.create({ maxTasks: 2 });
    const active = store.createTask({ id: 'active' });
    const finished = store.createTask({ id: 'finished' });
    store.updateStatus(finished.id, 'working');
    store.updateStatus(finished.id, 'completed');

    store.createTask({ id: 'newcomer' });

    expect(store.size()).toBe(2);
    expect(store.getTask(finished.id)).toBeUndefined();
    expect(store.getTask(active.id)?.id).toBe('active');
    expect(store.getTask('newcomer')?.id).toBe('newcomer');
  });

  it('rejects creating a task with an id that already exists', () => {
    const store = A2ATaskStore.create();
    store.createTask({ id: 'dup' });

    let caught: unknown;
    try {
      store.createTask({ id: 'dup' });
    } catch (err) {
      caught = err;
    }
    expect(isAiError(caught)).toBe(true);
    expect((caught as Error).message).toBe("Task with id 'dup' already exists");
    expect(store.size()).toBe(1);
  });

  it('omits history from getTask when history: false is requested', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask({ initialMessage: createTextMessage('Hello') });

    const withoutHistory = store.getTask(task.id, { history: false });
    expect(withoutHistory?.id).toBe(task.id);
    expect(withoutHistory && 'history' in withoutHistory).toBe(false);
    expect(store.getTask(task.id, { history: true })?.history?.length).toBe(1);
  });

  it('throws a not-found AiError when mutating an unknown task', () => {
    const store = A2ATaskStore.create();
    const artifact = { artifactId: 'a', parts: [] };
    const operations: (() => unknown)[] = [
      () => store.updateStatus('ghost', 'working'),
      () => store.appendMessage('ghost', createTextMessage('hi')),
      () => store.appendArtifact('ghost', artifact),
      () => store.cancelTask('ghost'),
    ];

    for (const operation of operations) {
      let caught: unknown;
      try {
        operation();
      } catch (err) {
        caught = err;
      }
      expect(isAiError(caught)).toBe(true);
      if (isAiError(caught)) {
        expect(caught.code).toBe('invalid-request');
        expect(caught.message).toBe("Task 'ghost' not found");
      }
    }
  });

  it('cancels without a status message when no reason is given', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask();

    const canceled = store.cancelTask(task.id);

    expect(canceled.status.state).toBe('canceled');
    expect(canceled.status.message).toBeUndefined();
    expect(canceled.history).toEqual([]);
    // Canceling again is a no-op that returns the same terminal task.
    expect(store.cancelTask(task.id, 'again')).toBe(canceled);
  });

  it('cancels immediately when binding an already-aborted signal', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask();
    const controller = new AbortController();
    controller.abort();
    const addSpy = spyOn(controller.signal, 'addEventListener');

    store.bindAbortSignal(task.id, controller.signal);

    const canceled = store.getTask(task.id);
    expect(canceled?.status.state).toBe('canceled');
    expect(canceled?.status.message?.parts).toEqual([
      { kind: 'text', text: 'Task canceled: Operation aborted' },
    ]);
    expect(addSpy).not.toHaveBeenCalled();
  });

  it('ignores bindAbortSignal for a missing signal or unknown task', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask();
    const controller = new AbortController();
    const addSpy = spyOn(controller.signal, 'addEventListener');

    store.bindAbortSignal(task.id);
    store.bindAbortSignal('ghost', controller.signal);
    controller.abort();

    expect(addSpy).not.toHaveBeenCalled();
    expect(store.getTask(task.id)?.status.state).toBe('submitted');
  });

  it('detaches the abort listener when a bound task is deleted', () => {
    const store = A2ATaskStore.create();
    const task = store.createTask();
    const controller = new AbortController();
    const removeSpy = spyOn(controller.signal, 'removeEventListener');
    store.bindAbortSignal(task.id, controller.signal);

    expect(store.deleteTask(task.id)).toBe(true);
    expect(removeSpy).toHaveBeenCalledTimes(1);
    expect(store.deleteTask(task.id)).toBe(false);

    // Re-creating the id and aborting must not cancel the new task.
    store.createTask({ id: task.id });
    controller.abort();
    expect(store.getTask(task.id)?.status.state).toBe('submitted');
  });

  it('detaches the abort listener of a terminal task evicted for capacity', () => {
    const store = A2ATaskStore.create({ maxTasks: 1 });
    const task = store.createTask({ id: 'bound' });
    const controller = new AbortController();
    const removeSpy = spyOn(controller.signal, 'removeEventListener');
    store.updateStatus(task.id, 'working');
    store.updateStatus(task.id, 'completed');
    // Bound after completion, so the listener is still attached at eviction time.
    store.bindAbortSignal(task.id, controller.signal);

    store.createTask({ id: 'next' });

    expect(store.getTask('bound')).toBeUndefined();
    expect(removeSpy).toHaveBeenCalledTimes(1);
  });
});
