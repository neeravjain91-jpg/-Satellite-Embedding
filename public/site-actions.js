// Registers Satellite-Embedding operations with the Open Agentic Web browser runtime.

const CANONICAL_DEPTHS = [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000];
const PRESET_REGIONS = ["arabian", "bob", "equatorial", "somali"];
const NAVIGATION_TABS = [
  "dashboard",
  "explorer",
  "reconstruction",
  "depth-profile",
  "embedding",
  "benchmarks",
  "validation",
  "methodology",
];

class OceanActions {
  static registerActions(actions) {
    actions.register(OceanActions.getStateAction());
    actions.register(OceanActions.getBenchmarksAction());
    actions.register(OceanActions.setLocationAction());
    actions.register(OceanActions.runReconstructionAction());
  }

  static getStateAction() {
    return {
      name: "get_ocean_state",
      description:
        "Read the currently selected North Indian Ocean coordinates (5-30N, 45-105E), depth (m), date, active dashboard view, and reconstruction simulation status.",
      effect: "read",
      inputSchema: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      execute: OceanActions.getState,
    };
  }

  static getState() {
    const app = typeof window !== "undefined" ? window.OceanApp : null;
    const loc = app?.getState?.().location || {
      lat: 15.25,
      lon: 72.5,
      date: "2020-12-15",
      depth: 100,
      region: "Arabian Sea",
      gridPoint: "15.25°N, 72.50°E",
    };
    const state = app?.getState?.() || {};
    return {
      currentTab: state.currentTab || "dashboard",
      location: loc,
      isSimulating: Boolean(state.isSimulating),
      simulationComplete: Boolean(state.simulationComplete),
      canonicalDepthsMeters: CANONICAL_DEPTHS,
      domainBounds: "5.00°N–30.00°N, 45.00°E–105.00°E (0.25° grid)",
      referenceTarget: "GLORYS12V1 Ocean Reanalysis (2020 Full Year)",
      prototypeMode:
        "Standalone client prototype using certified 2020 evaluation data and simulation views.",
    };
  }

  static getBenchmarksAction() {
    return {
      name: "get_benchmark_results",
      description:
        "Return verified B0-B8 benchmark model metrics (RMSE in deg C, percentage improvement over B1 climatology, parameter count, and context window) for subsurface ocean temperature reconstruction.",
      effect: "read",
      inputSchema: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      execute: OceanActions.getBenchmarks,
    };
  }

  static getBenchmarks() {
    const app = typeof window !== "undefined" ? window.OceanApp : null;
    const models = app?.getBenchmarks?.();
    return {
      designation: "Best-performing architecture among evaluated internal benchmarks: B8",
      testPartition: "Independent chronological split with purge buffer (Days 313-365 of 2020)",
      models: models || [
        { id: "B0", name: "Day-0 Persistence", rmse: 1.522, improvementPct: -20.97, parameters: 0 },
        { id: "B1", name: "Spatial-Depth Climatology", rmse: 1.2582, improvementPct: 0.0, parameters: 0 },
        { id: "B2", name: "Multi-Output Ridge", rmse: 1.0295, improvementPct: 18.18, parameters: 120 },
        { id: "B3", name: "Multi-Depth Random Forest", rmse: 1.0452, improvementPct: 16.93, parameters: 13289966 },
        { id: "B4", name: "Gradient Boosting (LightGBM)", rmse: 1.0288, improvementPct: 18.23, parameters: 750 },
        { id: "B5", name: "Pointwise MLP", rmse: 1.5524, improvementPct: -23.38, parameters: 26767 },
        { id: "B6", name: "Spatial CNN", rmse: 1.2702, improvementPct: -0.95, parameters: 30991 },
        { id: "B7", name: "Temporal GRU", rmse: 1.532, improvementPct: -21.76, parameters: 44111 },
        { id: "B8", name: "Spatiotemporal Embedding Network", rmse: 0.98, improvementPct: 22.11, parameters: 51200 },
      ],
    };
  }

  static setLocationAction() {
    return {
      name: "set_ocean_location",
      description:
        "Update the active North Indian Ocean coordinates (lat/lon), canonical depth (m), preset region, or UI view tab.",
      effect: "write",
      inputSchema: {
        type: "object",
        additionalProperties: false,
        properties: {
          lat: {
            type: "number",
            minimum: 5,
            maximum: 30,
            description: "Latitude in degrees North (5.0 to 30.0).",
          },
          lon: {
            type: "number",
            minimum: 45,
            maximum: 105,
            description: "Longitude in degrees East (45.0 to 105.0).",
          },
          depth: {
            type: "integer",
            enum: CANONICAL_DEPTHS,
            description: "Canonical ocean depth in meters.",
          },
          preset: {
            type: "string",
            enum: PRESET_REGIONS,
            description: "Named North Indian Ocean preset region.",
          },
          tab: {
            type: "string",
            enum: NAVIGATION_TABS,
            description: "Dashboard view tab to navigate to.",
          },
        },
      },
      execute: OceanActions.setLocation,
    };
  }

  static setLocation(args) {
    const app = typeof window !== "undefined" ? window.OceanApp : null;
    if (app) {
      if (args.preset) app.applyPresetLocation(args.preset);
      if (typeof args.lat === "number" && typeof args.lon === "number") {
        app.updateCoordinates(args.lat, args.lon);
      }
      if (typeof args.depth === "number") app.updateDepth(args.depth);
      if (args.tab) app.setCurrentTab(args.tab);
    }
    return {
      ok: true,
      updated: args,
      state: OceanActions.getState(),
    };
  }

  static runReconstructionAction() {
    return {
      name: "run_reconstruction_simulation",
      description:
        "Start the 8-stage B8 Spatiotemporal Embedding reconstruction pipeline simulation in the Reconstruction view. The browser asks the visitor to confirm first.",
      effect: "irreversible",
      inputSchema: {
        type: "object",
        additionalProperties: false,
        properties: {
          preset: {
            type: "string",
            enum: PRESET_REGIONS,
            description: "Optional region preset to select before running.",
          },
        },
      },
      execute: OceanActions.runReconstruction,
    };
  }

  static runReconstruction(args) {
    const app = typeof window !== "undefined" ? window.OceanApp : null;
    if (app) {
      if (args?.preset) app.applyPresetLocation(args.preset);
      app.setCurrentTab("reconstruction");
      app.startReconstruction();
    }
    return {
      ok: true,
      status: "Started 8-stage B8 Spatiotemporal Embedding reconstruction simulation.",
      state: OceanActions.getState(),
    };
  }
}

export const registerActions = OceanActions.registerActions;
