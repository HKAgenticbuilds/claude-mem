import { describe, it, expect, beforeEach, afterAll, mock } from 'bun:test';

import { ChromaSync } from '../../../src/services/sync/ChromaSync.js';
import { ChromaMcpManager } from '../../../src/services/sync/ChromaMcpManager.js';
import { ChromaSyncState } from '../../../src/services/sync/ChromaSyncState.js';
import { ChromaUnavailableError } from '../../../src/services/worker/search/errors.js';

// Circuit-breaker regression coverage (issue #3202).
//
// A collection whose HNSW segment is in a persistent failed state makes every
// chroma_add_documents call fail with the same deterministic tool-level
// error. Without the breaker, ChromaSync retries the same batches forever and
// each retry makes the chroma-mcp python replay its write-ahead log in memory
// (observed: ~20 GB physical footprint within 4 minutes). These tests cover
// the breaker decision logic against a mocked ChromaMcpManager; the rebuild
// pipeline itself is covered by the existing backfill tests.

const DETERMINISTIC_ERROR = new Error(
  'chroma-mcp tool "chroma_add_documents" returned error: Error executing tool chroma_add_documents: ' +
  "Failed to add documents to collection 'cm__test': Error executing plan: " +
  'Error sending backfill request to compactor: Failed to apply logs to the hnsw segment writer'
);

const chromaSyncStatics = ChromaSync as unknown as {
  breakerStates: Map<string, { consecutiveFailures: number; openUntilEpochMs: number; recovering: boolean }>;
  backfillStore: unknown;
  BREAKER_THRESHOLD: number;
};

const managerStatics = ChromaMcpManager as unknown as { instance: unknown };
const realInstance = managerStatics.instance;
const realReset = ChromaSyncState.reset;

type CallToolMock = ReturnType<typeof mock>;

function installCallTool(impl: (toolName: string) => Promise<unknown>): CallToolMock {
  const callTool = mock((toolName: string, _args: unknown) => impl(toolName));
  managerStatics.instance = { callTool };
  return callTool;
}

function toolCalls(callTool: CallToolMock, toolName: string): number {
  return callTool.mock.calls.filter(call => call[0] === toolName).length;
}

function makeDoc(id: string) {
  return { id, document: `doc ${id}`, metadata: { sqlite_id: 1, doc_type: 'observation' } };
}

beforeEach(() => {
  chromaSyncStatics.breakerStates.clear();
  chromaSyncStatics.backfillStore = null;
  (ChromaSyncState as { reset(): void }).reset = mock(() => {});
});

afterAll(() => {
  managerStatics.instance = realInstance;
  (ChromaSyncState as { reset(): void }).reset = realReset;
});

describe('ChromaSync circuit breaker', () => {
  it('trips after N consecutive deterministic failures and rebuilds the collection', async () => {
    const callTool = installCallTool(async (toolName) => {
      if (toolName === 'chroma_add_documents') {
        throw DETERMINISTIC_ERROR;
      }
      return {};
    });

    const sync = new ChromaSync('breaker-trip');
    for (let i = 0; i < chromaSyncStatics.BREAKER_THRESHOLD; i++) {
      expect(await sync.addDocuments([makeDoc(`d${i}`)])).toBe(0);
    }

    expect(toolCalls(callTool, 'chroma_delete_collection')).toBe(1);
    expect((ChromaSyncState.reset as CallToolMock).mock.calls.length).toBe(1);
    // Recovery succeeded (no backfill store registered — rebuild deferred),
    // so the breaker is closed again and writes resume.
    const state = chromaSyncStatics.breakerStates.get(sync.getCollectionName())!;
    expect(state.consecutiveFailures).toBe(0);
    expect(state.openUntilEpochMs).toBe(0);
  });

  it('does not count availability errors toward the breaker', async () => {
    const callTool = installCallTool(async (toolName) => {
      if (toolName === 'chroma_add_documents') {
        throw new ChromaUnavailableError('chroma-mcp connection in backoff');
      }
      return {};
    });

    const sync = new ChromaSync('breaker-availability');
    for (let i = 0; i < chromaSyncStatics.BREAKER_THRESHOLD + 2; i++) {
      await sync.addDocuments([makeDoc(`d${i}`)]);
    }

    expect(toolCalls(callTool, 'chroma_delete_collection')).toBe(0);
    const state = chromaSyncStatics.breakerStates.get(sync.getCollectionName());
    expect(state?.consecutiveFailures ?? 0).toBe(0);
  });

  it('a successful batch resets the consecutive-failure counter', async () => {
    let failNext = true;
    const callTool = installCallTool(async (toolName) => {
      if (toolName === 'chroma_add_documents' && failNext) {
        throw DETERMINISTIC_ERROR;
      }
      return {};
    });

    const sync = new ChromaSync('breaker-reset');
    for (let i = 0; i < chromaSyncStatics.BREAKER_THRESHOLD - 1; i++) {
      await sync.addDocuments([makeDoc(`fail${i}`)]);
    }
    failNext = false;
    await sync.addDocuments([makeDoc('ok')]);
    failNext = true;
    for (let i = 0; i < chromaSyncStatics.BREAKER_THRESHOLD - 1; i++) {
      await sync.addDocuments([makeDoc(`fail2-${i}`)]);
    }

    expect(toolCalls(callTool, 'chroma_delete_collection')).toBe(0);
  });

  it('holds the breaker open for a cooldown when recovery itself fails', async () => {
    const callTool = installCallTool(async (toolName) => {
      if (toolName === 'chroma_add_documents') {
        throw DETERMINISTIC_ERROR;
      }
      if (toolName === 'chroma_delete_collection') {
        throw new Error('chroma-mcp tool "chroma_delete_collection" returned error: nope');
      }
      return {};
    });

    const sync = new ChromaSync('breaker-cooldown');
    for (let i = 0; i < chromaSyncStatics.BREAKER_THRESHOLD; i++) {
      await sync.addDocuments([makeDoc(`d${i}`)]);
    }

    const state = chromaSyncStatics.breakerStates.get(sync.getCollectionName())!;
    expect(state.openUntilEpochMs).toBeGreaterThan(Date.now());

    // Breaker open: no further chroma traffic at all.
    const callsBefore = callTool.mock.calls.length;
    expect(await sync.addDocuments([makeDoc('blocked')])).toBe(0);
    expect(callTool.mock.calls.length).toBe(callsBefore);
  });

  it('invalidates every instance ensure-collection cache after recovery', async () => {
    const callTool = installCallTool(async (toolName) => {
      if (toolName === 'chroma_add_documents') {
        throw DETERMINISTIC_ERROR;
      }
      return {};
    });

    const sync = new ChromaSync('breaker-generation');
    for (let i = 0; i < chromaSyncStatics.BREAKER_THRESHOLD; i++) {
      await sync.addDocuments([makeDoc(`d${i}`)]);
    }
    const createCallsAfterTrip = toolCalls(callTool, 'chroma_create_collection');

    // Recovery bumped the generation: the same instance must re-create the
    // collection before its next write instead of trusting its cached flag.
    await sync.addDocuments([makeDoc('after-recovery')]).catch(() => {});
    expect(toolCalls(callTool, 'chroma_create_collection')).toBe(createCallsAfterTrip + 1);
  });
});
