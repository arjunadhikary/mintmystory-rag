import { Injectable, Logger } from '@nestjs/common';

export type SourceType = 'site_page' | 'story' | 'series';

export interface AssistantCitation {
  chunk_id: string;
  source_type: SourceType;
  title: string;
  url: string;
  section: string;
  source_text: string;
}

export interface AssistantAnswer {
  question: string;
  answer: string;
  grounded: boolean;
  citations: AssistantCitation[];
  latency_ms: number;
}

/**
 * Thin NestJS client for the MintMyStory Knowledge & Catalog RAG sidecar.
 * Fails cleanly if the RAG service is unreachable so the main API stays resilient.
 */
@Injectable()
export class AssistantService {
  private readonly logger = new Logger(AssistantService.name);
  private readonly baseUrl =
    process.env.RAG_SERVICE_URL?.replace(/\/$/, '') || 'http://localhost:8000';
  private readonly timeoutMs = Number(process.env.RAG_TIMEOUT_MS || 8000);

  async ask(
    question: string,
    options: { topK?: number; sourceTypes?: SourceType[]; rerank?: boolean } = {},
  ): Promise<AssistantAnswer> {
    try {
      const res = await fetch(`${this.baseUrl}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          top_k: options.topK ?? 5,
          mode: 'hybrid',
          rerank: options.rerank ?? false,
          source_types: options.sourceTypes ?? null,
        }),
        signal: AbortSignal.timeout(this.timeoutMs),
      });

      if (!res.ok) {
        this.logger.warn(`RAG /ask failed: HTTP ${res.status}`);
        return this.fallback(question);
      }

      return (await res.json()) as AssistantAnswer;
    } catch (err) {
      this.logger.warn(`RAG /ask error: ${(err as Error).message}`);
      return this.fallback(question);
    }
  }

  private fallback(question: string): AssistantAnswer {
    return {
      question,
      answer: 'The MintMyStory assistant is temporarily unavailable. Please try again shortly.',
      grounded: false,
      citations: [],
      latency_ms: 0,
    };
  }
}
