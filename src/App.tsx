import React, { Suspense, lazy, useEffect } from 'react';
import { useOceanState } from './state/useOceanState';
import { BENCHMARK_MODELS } from './mock/benchmarks';
import { Sidebar } from './components/layout/Sidebar';
import { Header } from './components/layout/Header';

// Lazy-loaded modular views for optimal initial bundle performance
const DashboardView = lazy(() => import('./components/views/DashboardView').then(m => ({ default: m.DashboardView })));
const OceanExplorerView = lazy(() => import('./components/views/OceanExplorerView').then(m => ({ default: m.OceanExplorerView })));
const ReconstructionView = lazy(() => import('./components/views/ReconstructionView').then(m => ({ default: m.ReconstructionView })));
const DepthProfileView = lazy(() => import('./components/views/DepthProfileView').then(m => ({ default: m.DepthProfileView })));
const EmbeddingView = lazy(() => import('./components/views/EmbeddingView').then(m => ({ default: m.EmbeddingView })));
const BenchmarksView = lazy(() => import('./components/views/BenchmarksView').then(m => ({ default: m.BenchmarksView })));
const ValidationView = lazy(() => import('./components/views/ValidationView').then(m => ({ default: m.ValidationView })));
const MethodologyView = lazy(() => import('./components/views/MethodologyView').then(m => ({ default: m.MethodologyView })));

export function App() {
  const oceanState = useOceanState();
  const { currentTab, setCurrentTab, location, updateDepth, updateDate } = oceanState;

  useEffect(() => {
    (window as unknown as { OceanApp?: unknown }).OceanApp = {
      getState: () => oceanState,
      getBenchmarks: () => BENCHMARK_MODELS,
      setCurrentTab: oceanState.setCurrentTab,
      updateCoordinates: oceanState.updateCoordinates,
      updateDate: oceanState.updateDate,
      updateDepth: oceanState.updateDepth,
      applyPresetLocation: oceanState.applyPresetLocation,
      startReconstruction: oceanState.startReconstruction,
    };
  }, [oceanState]);

  const renderActiveView = () => {
    switch (currentTab) {
      case 'dashboard':
        return <DashboardView oceanState={oceanState} />;
      case 'explorer':
        return <OceanExplorerView oceanState={oceanState} />;
      case 'reconstruction':
        return <ReconstructionView oceanState={oceanState} />;
      case 'depth-profile':
        return <DepthProfileView oceanState={oceanState} />;
      case 'embedding':
        return <EmbeddingView oceanState={oceanState} />;
      case 'benchmarks':
        return <BenchmarksView />;
      case 'validation':
        return <ValidationView />;
      case 'methodology':
        return <MethodologyView />;
      default:
        return <DashboardView oceanState={oceanState} />;
    }
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#05080e] text-slate-100 font-sans antialiased">
      {/* Persistent Left Sidebar */}
      <Sidebar
        currentTab={currentTab}
        onSelectTab={setCurrentTab}
        location={location}
      />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col h-full overflow-hidden">
        {/* Top Header Bar */}
        <Header
          currentTab={currentTab}
          location={location}
          onUpdateDepth={updateDepth}
          onUpdateDate={updateDate}
        />

        {/* Scrollable View Container */}
        <main className="flex-1 overflow-y-auto p-6 md:p-8 custom-scrollbar">
          <div className="max-w-7xl mx-auto pb-12">
            <Suspense
              fallback={
                <div className="flex flex-col items-center justify-center min-h-[450px] gap-3">
                  <div className="w-8 h-8 rounded-full border-2 border-cyan-400 border-t-transparent animate-spin" />
                  <span className="text-xs font-mono text-cyan-400 font-medium">Loading Module...</span>
                </div>
              }
            >
              {renderActiveView()}
            </Suspense>

            {/* Open Agentic Web Assistant Mount */}
            <section id="assistant" className="assistant" aria-labelledby="assistant-heading">
              <h2 id="assistant-heading">Ask Satellite Ocean AI Agent</h2>
              <p className="assistant-note">
                Explore North Indian Ocean subsurface temperature profiles (0–1000 m), compare B0–B8 model benchmarks, or run the B8 reconstruction simulation. Messages go to the LLM provider you configure below (BYOK).
              </p>
              <p id="assistant-status" role="status">
                Connecting the assistant… If this message stays, the assistant could not load. You can still use the platform directly.
              </p>
              <div id="agent-app">
                <div data-ns-slot="header"></div>
                <div className="assistant-panels">
                  <div data-ns-slot="chat"></div>
                  <div data-ns-slot="agents"></div>
                </div>
                <div data-ns-slot="settings"></div>
              </div>
            </section>
          </div>
        </main>

        {/* Bottom Technical Status Bar */}
        <footer className="bg-[#070b12] border-t border-slate-800/80 px-6 py-2.5 flex items-center justify-between text-[11px] text-slate-400 select-none flex-shrink-0">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
              <span className="text-slate-300 font-semibold">Local Prototype Standalone Mode</span>
            </div>
            <span className="text-slate-600">|</span>
            <span>Target: GLORYS Subsurface Temperature (15 Canonical Depths)</span>
          </div>

          <div className="flex items-center gap-4 font-mono text-[10px]">
            <span className="text-slate-500">Domain: 5°N–30°N, 45°E–105°E</span>
            <span className="text-cyan-400 font-bold">B8 Active (0.9800 °C Column-Avg RMSE)</span>
          </div>
        </footer>
      </div>
    </div>
  );
}

export default App;
