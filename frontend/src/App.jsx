import { useEffect, useMemo, useState } from "react";
import Plot from "react-plotly.js";
import { getHealth, getPcaPoints, getBoundary, getRawRows, predict } from "./api";
import "./App.css";

const FIELD_SPECS = [
  // These must match CreditInput exactly
  { key: "status", label: "Status", type: "number" },
  { key: "duration", label: "Duration", type: "number" },
  { key: "credit_history", label: "Credit History", type: "number" },
  { key: "purpose", label: "Purpose", type: "number" },
  { key: "amount", label: "Amount", type: "number" },
  { key: "savings", label: "Savings", type: "number" },
  { key: "employment_duration", label: "Employment Duration", type: "number" },
  { key: "installment_rate", label: "Installment Rate", type: "number" },
  { key: "personal_status", label: "Personal Status", type: "number" },
  { key: "other_debtors", label: "Other Debtors", type: "number" },
  { key: "present_residence", label: "Present Residence", type: "number" },
  { key: "property", label: "Property", type: "number" },
  { key: "age", label: "Age", type: "number" },
  { key: "other_installment_plans", label: "Other Installment Plans", type: "number" },
  { key: "housing", label: "Housing", type: "number" },
  { key: "number_credits", label: "Number Credits", type: "number" },
  { key: "job", label: "Job", type: "number" },
  { key: "people_liable", label: "People Liable", type: "number" },
  { key: "telephone", label: "Telephone", type: "number" },
  { key: "foreign_worker", label: "Foreign Worker", type: "number" },
];

function buildEmptyForm() {
  const obj = {};
  for (const f of FIELD_SPECS) obj[f.key] = "";
  return obj;
}

export default function App() {
  // health
  const [health, setHealth] = useState(null);

  // viz data
  const [points, setPoints] = useState([]);
  const [boundary, setBoundary] = useState(null); // {xs, ys, z}
  const [vizError, setVizError] = useState("");
  const [vizLoading, setVizLoading] = useState(true);

  // prediction
  const [form, setForm] = useState(buildEmptyForm());
  const [predResult, setPredResult] = useState(null); // {prediction, pca:{x,y}}
  const [predError, setPredError] = useState("");
  const [predLoading, setPredLoading] = useState(false);

  // table
  const [rows, setRows] = useState([]);
  const [total, setTotal] = useState(0);
  const [limit] = useState(25);
  const [offset, setOffset] = useState(0);
  const [tableError, setTableError] = useState("");
  const [tableLoading, setTableLoading] = useState(true);

  useEffect(() => {
    (async () => {
      try {
        const h = await getHealth();
        setHealth(h?.status ?? "unknown");
      } catch {
        setHealth("API not reachable");
      }
    })();
  }, []);

  useEffect(() => {
    (async () => {
      setVizLoading(true);
      try {
        setVizError("");
        const [pca, b] = await Promise.all([getPcaPoints(), getBoundary(200)]);
        setPoints(pca.points || []);
        setBoundary(b);
      } catch (e) {
        setVizError(
          e?.response?.data?.detail ||
            e?.message ||
            "Failed to load visualization data"
        );
      } finally {
        setVizLoading(false);
      }
    })();
  }, []);

  useEffect(() => {
    (async () => {
      setTableLoading(true);
      try {
        setTableError("");
        const data = await getRawRows(limit, offset);
        setRows(data.rows || []);
        setTotal(data.total || 0);
      } catch (e) {
        setTableError(
          e?.response?.data?.detail || e?.message || "Failed to load raw data"
        );
      } finally {
        setTableLoading(false);
      }
    })();
  }, [limit, offset]);

  const plotData = useMemo(() => {
    const goodX = [];
    const goodY = [];
    const badX = [];
    const badY = [];

    for (const p of points) {
      if (p.label === 1) {
        goodX.push(p.x);
        goodY.push(p.y);
      } else {
        badX.push(p.x);
        badY.push(p.y);
      }
    }

    const traces = [];

    if (boundary?.xs && boundary?.ys && boundary?.z) {
      traces.push({
        type: "heatmap",
        x: boundary.xs,
        y: boundary.ys,
        z: boundary.z,
        opacity: 0.45,
        showscale: false,
        hoverinfo: "skip",
      });
    }

    traces.push({
      type: "scattergl",
      mode: "markers",
      name: "Good (label=1)",
      x: goodX,
      y: goodY,
      marker: { size: 5 },
    });

    traces.push({
      type: "scattergl",
      mode: "markers",
      name: "Bad (label=0)",
      x: badX,
      y: badY,
      marker: { size: 5 },
    });

    if (predResult?.pca) {
      traces.push({
        type: "scatter",
        mode: "markers",
        name: "New applicant",
        x: [predResult.pca.x],
        y: [predResult.pca.y],
        marker: { size: 12, symbol: "x" },
      });
    }

    return traces;
  }, [points, boundary, predResult]);

  async function onSubmit(e) {
    e.preventDefault();
    setPredError("");
    setPredResult(null);
    setPredLoading(true);

    try {
      const payload = {};
      for (const f of FIELD_SPECS) {
        const raw = form[f.key];
        if (raw === "" || raw === null || raw === undefined) {
          throw new Error(`Missing field: ${f.key}`);
        }
        payload[f.key] = Number(raw);
        if (Number.isNaN(payload[f.key])) {
          throw new Error(`Invalid number for: ${f.key}`);
        }
      }

      const res = await predict(payload);
      setPredResult(res);
    } catch (e2) {
      setPredError(
        e2?.response?.data?.detail || e2?.message || "Prediction failed"
      );
    } finally {
      setPredLoading(false);
    }
  }

  const page = Math.floor(offset / limit) + 1;
  const totalPages = Math.max(1, Math.ceil(total / limit));

  return (
    <div className="app-container">
      <div style={{ marginBottom: 18 }}>
        <h1 style={{ margin: 0, fontSize: 26, color: "#111827" }}>
          Credit Risk Visualization System
        </h1>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: 10,
            marginTop: 8,
          }}
        >
          <span style={{ color: "#6b7280" }}>
            SVM model decision boundary in PCA space
          </span>

          <span className="badge badge-neutral">
            API: {health ?? "checking..."}
          </span>
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1.4fr 1fr",
          gap: 16,
          alignItems: "stretch",
        }}
      >
        {/* LEFT: Visualization */}
        <div className="card">
          <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
            <h2 className="section-title">Visualization</h2>
            {vizLoading ? (
              <span className="badge badge-neutral">Loading</span>
            ) : (
              <span className="badge badge-success">Ready</span>
            )}
          </div>

          <p className="helper-text">
            Dataset reduced to 2D using PCA, with the SVM decision boundary
            overlaid as a heatmap.
          </p>

          {vizError ? (
            <div style={{ color: "#b91c1c", fontWeight: 600 }}>{vizError}</div>
          ) : (
            <div
              style={{
                borderRadius: 10,
                overflow: "hidden",
                border: "1px solid #eef2f7",
                background: "#fff",
              }}
            >
              <Plot
                data={plotData}
                layout={{
                  height: 520,
                  margin: { l: 45, r: 20, t: 20, b: 45 },
                  xaxis: { title: "PCA 1" },
                  yaxis: { title: "PCA 2" },
                  legend: { orientation: "h" },
                  paper_bgcolor: "white",
                  plot_bgcolor: "white",
                }}
                config={{ displayModeBar: false, responsive: true }}
                style={{ width: "100%" }}
              />
            </div>
          )}

          {predResult && (
            <div
              style={{
                marginTop: 12,
                padding: 12,
                borderRadius: 10,
                background:
                  predResult.prediction === 1 ? "#dcfce7" : "#fee2e2",
                color: predResult.prediction === 1 ? "#166534" : "#991b1b",
                fontWeight: 700,
              }}
            >
              Prediction:{" "}
              {predResult.prediction === 1
                ? "Good / Low Risk (1)"
                : "Bad / High Risk (0)"}
            </div>
          )}
          {predError && (
            <div style={{ marginTop: 10, color: "#b91c1c", fontWeight: 600 }}>
              {predError}
            </div>
          )}
        </div>

        {/* RIGHT: Form */}
        <div className="card">
          <h2 className="section-title">Prediction Form</h2>
          <p className="helper-text">
            Enter a new applicant.
          </p>

          <form onSubmit={onSubmit}>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                gap: 10,
              }}
            >
              {FIELD_SPECS.map((f) => (
                <label key={f.key} style={{ display: "grid", gap: 4 }}>
                  <span style={{ fontSize: 12, color: "#374151" }}>
                    {f.label}
                  </span>
                  <input
                    type="number"
                    value={form[f.key]}
                    onChange={(e) =>
                      setForm((prev) => ({ ...prev, [f.key]: e.target.value }))
                    }
                    className="input-field"
                  />
                </label>
              ))}
            </div>

            <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
              <button
                type="submit"
                disabled={predLoading}
                className={`btn-primary ${predLoading ? "btn-disabled" : ""}`}
              >
                {predLoading ? "Predicting..." : "Predict"}
              </button>

              <button
                type="button"
                onClick={() => {
                  setForm(buildEmptyForm());
                  setPredResult(null);
                  setPredError("");
                }}
                className="btn-secondary"
              >
                Reset
              </button>
            </div>
          </form>

          <div style={{ marginTop: 12, color: "#6b7280", fontSize: 12 }}>
            Tip: Fill all fields before predicting to avoid validation errors.
          </div>
        </div>
      </div>

      {/* TABLE */}
      <div style={{ marginTop: 16 }} className="card">
        <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
          <h2 className="section-title">Data Inspection</h2>
          {tableLoading ? (
            <span className="badge badge-neutral">Loading</span>
          ) : (""
          )}
        </div>

        <p className="helper-text">
        </p>

        {tableError ? (
          <div style={{ color: "#b91c1c", fontWeight: 600 }}>{tableError}</div>
        ) : (
          <>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 10,
                marginBottom: 10,
                flexWrap: "wrap",
              }}
            >
              <button
                type="button"
                onClick={() => setOffset((o) => Math.max(0, o - limit))}
                disabled={offset === 0}
                className={`btn-secondary ${offset === 0 ? "btn-disabled" : ""}`}
              >
                Prev
              </button>

              <div style={{ color: "#374151", fontSize: 13 }}>
                Page <b>{page}</b> of <b>{totalPages}</b> (Total rows:{" "}
                <b>{total}</b>)
              </div>

              <button
                type="button"
                onClick={() =>
                  setOffset((o) =>
                    Math.min(o + limit, (totalPages - 1) * limit)
                  )
                }
                disabled={page >= totalPages}
                className={`btn-secondary ${
                  page >= totalPages ? "btn-disabled" : ""
                }`}
              >
                Next
              </button>
            </div>

            <div
              style={{
                overflow: "auto",
                maxHeight: 420,
                border: "1px solid #eef2f7",
                borderRadius: 10,
                background: "#fff",
              }}
            >
              <table className="data-table">
                <thead>
                  <tr>
                    {rows?.[0] &&
                      Object.keys(rows[0]).map((k) => (
                        <th
                          key={k}
                          style={{
                            position: "sticky",
                            top: 0,
                            whiteSpace: "nowrap",
                          }}
                        >
                          {k}
                        </th>
                      ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r, idx) => (
                    <tr key={idx}>
                      {Object.keys(r).map((k) => (
                        <td key={k} style={{ whiteSpace: "nowrap" }}>
                          {String(r[k])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
