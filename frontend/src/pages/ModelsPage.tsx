import { useEffect, useState } from "react";
import { api } from "../services/api";
import LoadingState from "../components/LoadingState";
import EmptyState from "../components/EmptyState";

type ModelMetrics = {
  precision?: number | null;
  recall?: number | null;
  f1?: number | null;
  roc_auc?: number | null;
  pr_auc?: number | null;
  false_positive_rate?: number | null;
  confusion_matrix?: Record<string, number> | null;
  n_samples?: number;
  threshold?: number;
};

export default function ModelsPage() {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [models, setModels] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    Promise.all([api.mlPerformance(), api.mlModels()]).then(([p, m]) => {
      setData(p);
      setModels(m);
    });
  }, []);

  if (!data) return <LoadingState label="Loading model performance…" />;
  if (data.status === "empty") {
    return (
      <EmptyState
        title="No evaluation metrics yet"
        detail="Train models via scripts/train_models.py or POST /api/ml/train. Metrics are never fabricated."
      />
    );
  }

  const metrics = (data.metrics || {}) as Record<string, unknown>;
  const modelBlocks = ["transformer", "lstm", "hybrid", "isolation_forest"]
    .map((name) => ({ name, m: metrics[name] as ModelMetrics | undefined }))
    .filter((x) => x.m);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-semibold">ML Model Performance</h1>
        <p className="mt-1 text-sm text-soc-muted">
          Actual evaluation results from the latest training run.
        </p>
      </div>
      {data.disclaimer ? (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-100">
          {String(data.disclaimer)}
        </div>
      ) : null}
      <div className="panel p-4 text-sm text-soc-muted">
        Models loaded: {String(models?.model_loaded)} · Last trained: {String(models?.last_trained_at || "—")} ·
        Mode: {String(data.data_mode)}
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {modelBlocks.map(({ name, m }) => (
          <div key={name} className="panel p-4">
            <h2 className="mb-3 font-display text-lg capitalize">{name.replace("_", " ")}</h2>
            <div className="grid grid-cols-2 gap-3 text-sm">
              {[
                ["Precision", m?.precision],
                ["Recall", m?.recall],
                ["F1", m?.f1],
                ["ROC-AUC", m?.roc_auc],
                ["PR-AUC", m?.pr_auc],
                ["FPR", m?.false_positive_rate],
              ].map(([label, value]) => (
                <div key={String(label)} className="rounded-lg border border-soc-border/60 px-3 py-2">
                  <div className="text-xs text-soc-muted">{label}</div>
                  <div className="font-mono text-lg">
                    {value === null || value === undefined ? "—" : Number(value).toFixed(3)}
                  </div>
                </div>
              ))}
            </div>
            {m?.confusion_matrix ? (
              <div className="mt-3 text-xs text-soc-muted">
                Confusion: TN {m.confusion_matrix.tn} · FP {m.confusion_matrix.fp} · FN {m.confusion_matrix.fn} · TP{" "}
                {m.confusion_matrix.tp}
              </div>
            ) : null}
          </div>
        ))}
      </div>
    </div>
  );
}
