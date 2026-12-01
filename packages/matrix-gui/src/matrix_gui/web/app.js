(() => {
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const stages = ["input", "perception", "path", "exploration", "exploitation", "prediction_assignment"];
  const copy = {
    it: {
      subtitle: "open doors in the nano-MATRIX world", chooseProblem: "Scegli il problema", pathPromise: "Scelgo io il percorso e gli algoritmi",
      molecule: "Molecola", moleculeLead: "Una singola molecola flessibile", fragments: "Frammenti", fragmentsLead: "Percorso per più frammenti", polypeptide: "Polipeptide", polypeptideLead: "Sequenza e diedri del backbone", polypeptideTitle: "Costruisci un polipeptide", polypeptideLeadLong: "La struttura iniziale è fully extended (C5): ω=180°; specifica φ, ψ e, se necessario, χ.", residueCount: "Numero di residui", generateResidues: "Prepara residui", buildPolypeptide: "Costruisci struttura C5", residue: "Residuo", phi: "φ", psi: "ψ", chi: "χ (opzionale)", nCapping: "N-terminale", cCapping: "C-terminale", capAmine: "Ammina", capFormyl: "Formile", capAcetyl: "Acetile", capCarboxylic: "Acido carbossilico", capAmide: "Ammide", capNMA: "N-metilammide",
      moleculePath: "MOLECOLA", back: "Indietro", continue: "Continua", inputKicker: "INPUT", inputTitle: "Acquisisci la molecola",
      inputLead: "Fornisci un file XYZ, un output QM, un FCHK, uno SMILES o scegli dal catalogo LCB26.", inputType: "Tipo di input", chooseCatalog: "Scegli dal catalogo", catalogAminoAcids: "Aminoacidi", catalogResidues: "Dipeptidi analoghi", catalogDnaBases: "Basi del DNA", catalogSugars: "Zuccheri", catalogPahs: "PAH", catalogDrugs: "Farmaci", catalogCage: "Sistemi gabbia/tensionati", catalogNHeterocycles: "Eterocicli N", catalogOSHeterocycles: "Eterocicli O/S", catalogCarbonyls: "Carbonili/acidi", catalogHalogenated: "Alogenati", catalogSPB: "S/P/B", catalogMiscellaneous: "Miscellanea", qmProgram: "Programma del file QM",
      catalogTitle: "Scegli dal catalogo LCB26", catalogLead: "Seleziona una famiglia, un aminoacido o residuo e la conformazione.", openCatalog: "Apri il catalogo", catalogFamily: "Famiglia", catalogResidue: "Aminoacido / residuo", catalogConformer: "Conformazione", catalogLevel: "Livello geometrico",
      source: "Percorso del file o SMILES", geometryQuality: "Qualità della geometria", qualityAuto: "Automatica", qualityGood: "Geometria già buona", qualityPreoptimize: "Richiede preottimizzazione", charge: "Carica", multiplicity: "Molteplicità", acquire: "Acquisisci molecola",
      preview: "Rappresentazione 2D", show3d: "Apri in Avogadro", acquired: "Molecola acquisita. La rappresentazione 2D è stata generata automaticamente da SWITCH.",
      perceptionTitle: "ORACLE + SMITH", perceptionLead: "Descrizione, simmetria, cariche, ordini di legame, sintoni e coordinate SONIC.",
      waiting: "In attesa dell’input.", runPerception: "Avvia ORACLE",
      cartesianSymmetryTitle: "Quasi-simmetria rilevata", retainCartesian: "Mantieni la geometria", applyCartesian: "Simmetrizza le Cartesiane",
      cartesianSymmetryMessage: "ORACLE propone il gruppo {group}. La soglia minima richiesta è {threshold} Å. Vuoi simmetrizzare le coordinate Cartesiane?",
      sonicChoiceTitle: "Come costruire le SONIC?", sonicChoiceLead: "ORACLE ha terminato. Scegli ora se applicare la simmetria alle coordinate SONIC.",
      sonicEffectiveSymmetry: "Le SONIC possono essere simmetrizzate nel gruppo effettivo {group} della geometria accettata.", sonicC1: "La geometria accettata è C1: le SONIC non possono essere simmetrizzate.",
      buildPlainSonic: "SONIC non simmetrizzate", buildSymmetricSonic: "SONIC simmetrizzate", notSymmetrized: "Non simmetrizzata",
      oracleResults: "Risultati della percezione", oracleReport: "Cariche, ordini di legame e sintoni", viewSonic: "Visualizza le coordinate SONIC",
      sonicCoordinates: "Coordinate SONIC", filterFamily: "Famiglia", searchCoordinate: "Cerca coordinata", coordinate: "Coordinata",
      family: "Famiglia", symmetry: "Simmetria", definition: "Definizione", quality: "Qualità", allFamilies: "Tutte le famiglie",
      atoms: "Atomi", nonredundant: "Non ridondanti (3N−6)", pointGroup: "Gruppo di simmetria", rings: "Anelli", bonds: "Legami", sonicCount: "SONIC",
      cartesianStatus: "Stato Cartesiane", exactSymmetry: "Simmetria esatta", quasiSymmetry: "Quasi-simmetria: decisione richiesta", cartesianSymmetrized: "Cartesiane simmetrizzate", cartesianRetained: "Geometria non simmetrica mantenuta", noSymmetry: "Nessuna simmetria (C1)",
      coordinatesShown: "coordinate mostrate", sonicRank: "coordinate indipendenti", localSymmetry: "locale", viewerOpened: "Visualizzatore MATRIX delle SONIC aperto.",
      pathKicker: "MOLECOLA", pathTitle: "Scegli il percorso", pathLead: "La presenza e la selezione di coordinate soft determinano il percorso successivo.",
      semiRigid: "Semi-rigid", semiRigidLead: "Direttamente a exploitation", flexible: "Flexible", flexibleLead: "Prima exploration, poi exploitation",
      explorationTitle: "Esplora le coordinate soft", explorationLead: "Scegli quali coordinate esplorare e quali scansionare con periodicità definita.",
      explorationNote: "Le orientazioni alternative vengono generate in questa fase.", exploitationTitle: "Costruisci il livello armonico",
      exploitationLead: "KEYMAKER organizza il calcolo QM e lascia il risultato ispezionabile.", stationaryPoint: "Punto stazionario", minimum: "Minimo", transitionState: "Stato di transizione", method: "Metodo", program: "Programma QM",
      optimizer: "Ottimizzatore", xtbModel: "Modello xTB", gdvCoordinates: "Coordinate dell’ottimizzatore GDV", machine: "Macchina",
      processors: "Processori", memory: "Memoria (GB)", hessian: "Calcolare anche l’Hessiano", prepareInput: "Prepara input",
      launch: "Lancia in background", inspectInput: "Ispeziona input", inspectOutput: "Ispeziona output", analyzeHessian: "Analizza Hessiano",
      pauseJob: "Pausa", resumeJob: "Riprendi", cancelJob: "Annulla", restartJob: "Rilancia",
      qmJob: "Job", qmPhase: "Fase", qmBackend: "Backend", qmTarget: "Macchina", qmResources: "Risorse", qmNoJob: "Nessun job attivo",
      hessianAnalysis: "Analisi dell’Hessiano", cartesianHeatmap: "Heat map cartesiana", sonicHeatmap: "Heat map SONIC", viewNormalModes: "Visualizza modi normali", pedThreshold: "Soglia relativa al massimo del modo", frequencies: "Frequenze", close: "Chiudi",
      predictionTitle: "Prediction / Assignment",
      predictionLead: "Il seguito anharmonico usa gli Hessiani e gli artefatti prodotti da exploitation.", predictionReady: "In attesa dei risultati di exploitation.",
      anharmonic: "Contributi anharmonici", stageInput: "Input", stagePerception: "Perception", stagePath: "Percorso", stageExploration: "Exploration",
      stageExploitation: "Exploitation", stagePrediction: "Prediction / Assignment", mode: "Modo"
    },
    en: {
      subtitle: "open doors in the nano-MATRIX world", chooseProblem: "Choose the Problem", pathPromise: "I’ll Select the Path and the Algorithms",
      molecule: "Molecule", moleculeLead: "A single flexible molecule", fragments: "Fragments", fragmentsLead: "A separate path for fragments", polypeptide: "Polypeptide", polypeptideLead: "Sequence and backbone dihedrals", polypeptideTitle: "Build a polypeptide", polypeptideLeadLong: "The starting structure is fully extended (C5): ω=180°; specify φ, ψ and, if needed, χ.", residueCount: "Number of residues", generateResidues: "Prepare residues", buildPolypeptide: "Build C5 structure", residue: "Residue", phi: "φ", psi: "ψ", chi: "χ (optional)", nCapping: "N terminus", cCapping: "C terminus", capAmine: "Amine", capFormyl: "Formyl", capAcetyl: "Acetyl", capCarboxylic: "Carboxylic acid", capAmide: "Amide", capNMA: "N-methylamide",
      moleculePath: "MOLECULE", back: "Back", continue: "Continue", inputKicker: "INPUT", inputTitle: "Acquire the molecule",
      inputLead: "Provide an XYZ file, a QM output, an FCHK, a SMILES, or choose from the LCB26 catalogue.", inputType: "Input type", chooseCatalog: "Choose from the catalogue", catalogAminoAcids: "Amino acids", catalogResidues: "Dipeptide analogues", catalogDnaBases: "DNA bases", catalogSugars: "Sugars", catalogPahs: "PAH", catalogDrugs: "Drugs", catalogCage: "Cage / strained systems", catalogNHeterocycles: "N heterocycles", catalogOSHeterocycles: "O/S heterocycles", catalogCarbonyls: "Carbonyls / acids", catalogHalogenated: "Halogenated", catalogSPB: "S/P/B compounds", catalogMiscellaneous: "Miscellaneous", qmProgram: "QM program of the file",
      catalogTitle: "Choose from the LCB26 catalogue", catalogLead: "Select a family, an amino acid or residue, and its conformation.", openCatalog: "Open catalogue", catalogFamily: "Family", catalogResidue: "Amino acid / residue", catalogConformer: "Conformation", catalogLevel: "Geometry level",
      source: "File path or SMILES", geometryQuality: "Geometry quality", qualityAuto: "Automatic", qualityGood: "Geometry already good", qualityPreoptimize: "Requires preoptimization", charge: "Charge", multiplicity: "Multiplicity", acquire: "Acquire molecule",
      preview: "2D representation", show3d: "Open in Avogadro", acquired: "Molecule acquired. SWITCH generated the 2D representation automatically.",
      perceptionTitle: "ORACLE + SMITH", perceptionLead: "Description, symmetry, charges, bond orders, synthons and SONIC coordinates.",
      waiting: "Waiting for input.", runPerception: "Run ORACLE",
      cartesianSymmetryTitle: "Quasi-symmetry detected", retainCartesian: "Keep the geometry", applyCartesian: "Symmetrize Cartesians",
      cartesianSymmetryMessage: "ORACLE proposes the {group} group. The minimum required threshold is {threshold} Å. Do you want to symmetrize the Cartesian coordinates?",
      sonicChoiceTitle: "How should the SONICs be built?", sonicChoiceLead: "ORACLE has finished. Choose now whether symmetry should be applied to the SONIC coordinates.",
      sonicEffectiveSymmetry: "The SONICs can be symmetrized in the effective {group} group of the accepted geometry.", sonicC1: "The accepted geometry is C1: the SONICs cannot be symmetrized.",
      buildPlainSonic: "Non-symmetrized SONICs", buildSymmetricSonic: "Symmetrized SONICs", notSymmetrized: "Not symmetrized",
      oracleResults: "Perception results", oracleReport: "Charges, bond orders and synthons", viewSonic: "Visualize the SONIC coordinates",
      sonicCoordinates: "SONIC coordinates", filterFamily: "Family", searchCoordinate: "Search coordinate", coordinate: "Coordinate",
      family: "Family", symmetry: "Symmetry", definition: "Definition", quality: "Quality", allFamilies: "All families",
      atoms: "Atoms", nonredundant: "Non-redundant (3N−6)", pointGroup: "Point group", rings: "Rings", bonds: "Bonds", sonicCount: "SONICs",
      cartesianStatus: "Cartesian status", exactSymmetry: "Exact symmetry", quasiSymmetry: "Quasi-symmetry: decision required", cartesianSymmetrized: "Cartesian coordinates symmetrized", cartesianRetained: "Non-symmetric geometry retained", noSymmetry: "No symmetry (C1)",
      coordinatesShown: "coordinates shown", sonicRank: "independent coordinates", localSymmetry: "local", viewerOpened: "MATRIX SONIC viewer opened.",
      pathKicker: "MOLECULE", pathTitle: "Choose the path", pathLead: "The presence and selection of soft coordinates determine the next path.",
      semiRigid: "Semi-rigid", semiRigidLead: "Directly to exploitation", flexible: "Flexible", flexibleLead: "Exploration first, then exploitation",
      explorationTitle: "Explore the soft coordinates", explorationLead: "Choose which coordinates to explore and which to scan with a defined periodicity.",
      explorationNote: "Alternative orientations are generated during this stage.", exploitationTitle: "Build the harmonic level",
      exploitationLead: "KEYMAKER organizes the QM calculation and keeps its result inspectable.", stationaryPoint: "Stationary point", minimum: "Minimum", transitionState: "Transition state", method: "Method", program: "QM program",
      optimizer: "Optimizer", xtbModel: "xTB model", gdvCoordinates: "GDV optimizer coordinates", machine: "Machine",
      processors: "Processors", memory: "Memory (GB)", hessian: "Also calculate the Hessian", prepareInput: "Prepare input",
      launch: "Launch in background", inspectInput: "Inspect input", inspectOutput: "Inspect output", analyzeHessian: "Analyze Hessian",
      pauseJob: "Pause", resumeJob: "Resume", cancelJob: "Cancel", restartJob: "Restart",
      qmJob: "Job", qmPhase: "Phase", qmBackend: "Backend", qmTarget: "Machine", qmResources: "Resources", qmNoJob: "No active job",
      hessianAnalysis: "Hessian analysis", cartesianHeatmap: "Cartesian heat map", sonicHeatmap: "SONIC heat map", viewNormalModes: "Visualize normal modes", pedThreshold: "Threshold relative to mode maximum", frequencies: "Frequencies", close: "Close",
      predictionTitle: "Prediction / Assignment",
      predictionLead: "The anharmonic stage uses the Hessians and artifacts produced by exploitation.", predictionReady: "Waiting for exploitation results.",
      anharmonic: "Anharmonic contributions", stageInput: "Input", stagePerception: "Perception", stagePath: "Path", stageExploration: "Exploration",
      stageExploitation: "Exploitation", stagePrediction: "Prediction / Assignment", mode: "Mode"
    }
  };

  copy.it.catalogNoncanonicalAminoAcids = "Aminoacidi non canonici";
  copy.en.catalogNoncanonicalAminoAcids = "Non-canonical amino acids";
  copy.it.catalogTerpenes = "Terpeni";
  copy.en.catalogTerpenes = "Terpenes";
  copy.it.catalogCriegee = "Intermedi di Criegee";
  copy.en.catalogCriegee = "Criegee intermediates";
  copy.it.catalogHormones = "Ormoni";
  copy.en.catalogHormones = "Hormones";
  copy.it.explorationKeymakerTitle = "Decisione guidata da KEYMAKER";
  copy.en.explorationKeymakerTitle = "KEYMAKER-guided decision";
  copy.it.explorationKeymakerLead = "Classifica i diedri in soft e hard. I valori hard definiscono bacini distinti, esplorati con GA separati.";
  copy.en.explorationKeymakerLead = "Classify dihedrals as soft or hard. Hard values define separate basins explored by independent GAs.";
  copy.it.explorationClassify = "Conferma soft/hard";
  copy.en.explorationClassify = "Confirm soft/hard";
  copy.it.explorationConfigure = "Prepara bacini e GA";
  copy.en.explorationConfigure = "Prepare basins and GAs";
  copy.it.explorationAnalyze = "Analizza con CYPHER";
  copy.en.explorationAnalyze = "Analyze with CYPHER";
  copy.it.explorationLaunch = "Lancia GA separati";
  copy.en.explorationLaunch = "Launch separate GAs";

  const familyCopy = {
    it: { STRETCH: "Stretching", BEND: "Bending esociclico", CYCLIC_BEND: "Bending endociclico", TORSION: "Torsione esociclica", RING_PUCKER_COMPONENT: "Ring puckering", OUT_OF_PLANE: "Out-of-plane", BUTTERFLY: "Butterfly", LINEAR_BEND: "Angolo lineare", SPECIAL: "Coordinata speciale" },
    en: { STRETCH: "Stretching", BEND: "Exocyclic bending", CYCLIC_BEND: "Endocyclic bending", TORSION: "Exocyclic torsion", RING_PUCKER_COMPONENT: "Ring puckering", OUT_OF_PLANE: "Out-of-plane", BUTTERFLY: "Butterfly", LINEAR_BEND: "Linear angle", SPECIAL: "Special coordinate" }
  };
  const stageKeys = { input: "stageInput", perception: "stagePerception", path: "stagePath", exploration: "stageExploration", exploitation: "stageExploitation", prediction_assignment: "stagePrediction" };
  const requestedView = new URLSearchParams(window.location.search).get("view");
  let locale = localStorage.getItem("keymaker-locale") || "it";
  let stage = stages.includes(requestedView) ? requestedView : "input";
  let problem = requestedView ? "molecule" : "";
  let selectedPath = "";
  let state = null;
  let executionTargets = [];
  let explorationAnalysis = null;
  let sessionToken = "";
  let sonicCoordinates = [];
  let sonicSymmetrized = false;
  let perceptionRenderId = 0;
  let hessianAnalysis = null;
  let lcb26Catalog = null;
  const artifactCache = new Map();

  const text = (key) => copy[locale][key] || key;
  const familyLabel = (family) => familyCopy[locale][family] || String(family || "—").replaceAll("_", " ");
  const escapeHtml = (value) => String(value ?? "").replace(/[&<>'"]/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[character]);

  function localizedProgressDetail(detail) {
    const value = String(detail || '').trim();
    const exit = value.match(/^uscita del tool:\s*(\d+)$/i);
    if (locale === 'en') {
      if (value === 'avviato in background') return 'launched in background';
      if (value === 'completato') return 'completed';
      if (value === 'il tool non ha prodotto il risultato atteso') return 'the tool did not produce the expected result';
      if (exit) return `tool exit code: ${exit[1]}`;
      return value;
    }
    const translations = {
      'Optimizing geometry with native xTB': 'Ottimizzazione della geometria con xTB nativo',
      'Computing one final Hessian on optimized geometry': 'Calcolo di un solo Hessiano finale sulla geometria ottimizzata',
      'Final Hessian complete': 'Hessiano finale completato',
      'Geometry optimization complete': 'Ottimizzazione della geometria completata'
    };
    return translations[value] || value;
  }

  function localizedMessage(message) {
    const value = String(message || '').trim();
    if (!value) return '';
    if (locale === 'en') {
      let match = value.match(/^Input QM pronto:\s*(.*)$/);
      if (match) return `QM input ready: ${match[1]}`;
      match = value.match(/^Risultato riutilizzato dalla cache:\s*(.*)$/);
      if (match) return `Result reused from cache: ${match[1]}`;
      match = value.match(/^Job (\S+) avviato in background;/);
      if (match) return `Job ${match[1]} launched in background; KEYMAKER will continue to show its progress.`;
      if (value === 'Job in coda: attesa delle risorse globali') return 'Job queued: waiting for global resources.';
      match = value.match(/^Richiesta (\S+) #(\d+) pronta per ([^;:]+)(?:; gli step lunghi saranno eseguiti in background)?:\s*(.*)$/);
      if (match) return `${match[1]} request #${match[2]} ready for ${match[3]}; long steps will run in background: ${match[4]}`;
      match = value.match(/^In attesa del risultato verificabile(?:\s+(\d+\/\d+))?:\s*(.*)$/);
      if (match) return `Waiting for a verifiable result${match[1] ? ` ${match[1]}` : ''}: ${localizedProgressDetail(match[2])}`;
      if (value.startsWith('Sistema acquisito e mostrato in Avogadro.')) return text('acquired');
      match = value.match(/^Classificazione SONIC confermata:\s*(\d+) soft,\s*(\d+) (?:stiff|hard)$/);
      if (match) return `SONIC classification confirmed: ${match[1]} soft, ${match[2]} hard`;
      return value;
    }
    let match = value.match(/^ORACLE verified (\d+) atoms, (\d+) bonds and (\d+) rings\. Point group: ([^.]+)\. Choose whether SMITH should symmetrize the SONIC coordinates\.$/);
    if (match) return `ORACLE ha verificato ${match[1]} atomi, ${match[2]} legami e ${match[3]} anelli. Gruppo di simmetria: ${match[4]}. Scegliere se simmetrizzare le coordinate SONIC con SMITH.`;
    match = value.match(/^SMITH verified (\d+) (non-symmetrized|symmetrized) independent SONIC coordinates \(rank (\d+)\/(\d+)\)\.$/);
    if (match) return `SMITH ha verificato ${match[1]} coordinate SONIC indipendenti ${match[2] === 'symmetrized' ? 'simmetrizzate' : 'non simmetrizzate'} (rango ${match[3]}/${match[4]}).`;
    match = value.match(/^In attesa del risultato verificabile(?:\s+(\d+\/\d+))?:\s*(.*)$/);
    if (match) return `In attesa del risultato verificabile${match[1] ? ` ${match[1]}` : ''}: ${localizedProgressDetail(match[2])}`;
    if (value === 'Native QM-program optimization completed.') return 'Ottimizzazione con il programma QM nativo completata.';
    if (value === 'MATRIX LINK optimization completed.') return 'Ottimizzazione MATRIX LINK completata.';
    match = value.match(/^Native QM-program optimization completed in (\d+) steps\.$/);
    if (match) return `Ottimizzazione con il programma QM nativo completata in ${match[1]} step.`;
    match = value.match(/^MATRIX LINK optimization completed in (\d+) steps\.$/);
    if (match) return `Ottimizzazione MATRIX LINK completata in ${match[1]} step.`;
    return localizedProgressDetail(value);
  }

  function updateInputChoices() {
    const kind = $('#input-type').value;
    const prefix = locale === 'it' ? '/percorso' : '/path';
    const catalog = kind === 'LCB26_CATALOG';
    $('#input-source').required = !catalog;
    $('#input-source').disabled = catalog;
    $('#input-source').placeholder = kind === 'SMILES' ? 'C1CCCCC1' : kind === 'FCHK' ? `${prefix}/molecule.fchk` : `${prefix}/molecule.xyz`;
    $('#input-program-row').classList.toggle('hidden', !['QM_OUTPUT', 'FCHK'].includes(kind));
    $('#input-quality-row').classList.toggle('hidden', ['LCB26_CATALOG', 'SMILES'].includes(kind));
    $('#lcb26-catalog-picker').classList.toggle('hidden', !catalog);
    $('#input-program').disabled = kind === 'FCHK';
    if (kind === 'FCHK') $('#input-program').value = 'Gaussian';
    if (catalog && !lcb26Catalog) loadLcb26Catalog();
  }

  function catalogFamilyData() {
    return lcb26Catalog?.families?.[$('#lcb26-family').value] || null;
  }

  function renderLcb26Residues() {
    const family = catalogFamilyData();
    const residue = $('#lcb26-residue');
    const previous = residue.value;
    residue.innerHTML = (family?.choices || []).map((choice) =>
      `<option value="${escapeHtml(choice.three_letter)}">${escapeHtml(choice.three_letter)} · ${escapeHtml(choice.name)}</option>`
    ).join('');
    if ([...residue.options].some((option) => option.value === previous)) residue.value = previous;
    renderLcb26Conformers();
  }

  function renderLcb26Conformers() {
    const family = catalogFamilyData();
    const choice = (family?.choices || []).find((item) => item.three_letter === $('#lcb26-residue').value);
    const conformer = $('#lcb26-conformer');
    const previous = conformer.value;
    conformer.innerHTML = (choice?.conformers || []).map((variant) =>
      `<option value="${escapeHtml(variant)}">${escapeHtml(variant)}</option>`
    ).join('');
    if ([...conformer.options].some((option) => option.value === previous)) conformer.value = previous;
    const selectedArtifact = (choice?.artifacts || []).find((item) => item.conformer === conformer.value);
    const levels = selectedArtifact?.levels || {};
    const level = $('#lcb26-level');
    const previousLevel = level.value;
    level.innerHTML = ['L2', 'PL2', 'L1', 'PL1'].filter((name) => levels[name]).map((name) =>
      `<option value="${name}">${name}</option>`
    ).join('');
    if ([...level.options].some((option) => option.value === previousLevel)) level.value = previousLevel;
    if (!level.options.length) level.innerHTML = `<option value="FALLBACK">${locale === 'it' ? 'Fallback (da calcolare)' : 'Fallback (to be calculated)'}</option>`;
    const available = Boolean(selectedArtifact?.available);
    const label = locale === 'it'
      ? (available ? `Disponibile: livelli selezionabili ${[...level.options].map((item) => item.value).join(', ')}.` : 'Non disponibile: verrà usato il fallback Ala e saranno richiesti L0 → L1 → PL1.')
      : (available ? `Available: selectable levels ${[...level.options].map((item) => item.value).join(', ')}.` : 'Unavailable: the Ala fallback will be used and L0 → L1 → PL1 will be requested.');
    $('#lcb26-availability').textContent = label;
    $('#lcb26-availability').classList.toggle('km-catalog-available', available);
  }

  let catalogDialogFamily = 'amino_acids';
  function renderLcb26Dialog() {
    const family = lcb26Catalog?.families?.[catalogDialogFamily];
    const grid = $('#lcb26-catalog-grid');
    if (!family) { grid.innerHTML = ''; return; }
    $$('[data-catalog-family]').forEach((button) => button.classList.toggle('km-primary', button.dataset.catalogFamily === catalogDialogFamily));
    grid.innerHTML = family.choices.map((choice) => {
      const artifacts = choice.artifacts || [];
      const provenance = choice.provenance || {};
      const provenanceLabel = provenance.selection_status === 'available'
        ? `${locale === 'it' ? 'Disponibile' : 'Available'} · ${(provenance.available_levels || []).join(' / ')}`
        : (locale === 'it' ? 'In attesa di calcolo' : 'Pending calculation');
      const preview = artifacts.find((item) => item.preview_url)?.preview_url || '';
      const variants = artifacts.map((item) => {
        const enabled = Object.values(item.levels || {}).some(Boolean);
        const label = item.conformer === 'default'
          ? Object.entries(item.levels || {}).filter(([, path]) => path).map(([level]) => level).join(' / ') || (locale === 'it' ? 'fallback' : 'fallback')
          : item.conformer;
        return `<button type="button" class="km-catalog-variant ${enabled ? '' : 'km-catalog-disabled'}" data-catalog-code="${escapeHtml(choice.three_letter)}" data-catalog-conformer="${escapeHtml(item.conformer)}" ${enabled ? '' : 'disabled'}>${escapeHtml(label)}${enabled ? '' : ' · ' + (locale === 'it' ? 'fallback' : 'fallback')}</button>`;
      }).join('');
      return `<article class="km-catalog-item ${choice.available ? 'km-catalog-item-ready' : ''}"><div class="km-catalog-image">${preview ? `<img src="${escapeHtml(preview)}" alt="${escapeHtml(choice.name)}" />` : '<span>—</span>'}</div><h3>${escapeHtml(choice.three_letter)}</h3><p>${escapeHtml(choice.name)}</p><small class="km-catalog-provenance">${escapeHtml(provenanceLabel)}</small><div class="km-catalog-variants">${variants}</div></article>`;
    }).join('');
    $('#lcb26-catalog-status').textContent = locale === 'it'
      ? 'Sono selezionabili solo le geometrie L2/PL2, L1 o PL1 presenti in LCB26; gli altri elementi sono disabilitati.'
      : 'Only L2/PL2, L1 or PL1 geometries present in LCB26 are selectable; other entries are disabled.';
    $$('.km-catalog-variant').forEach((button) => button.addEventListener('click', () => {
      $('#lcb26-family').value = catalogDialogFamily;
      renderLcb26Residues();
      $('#lcb26-residue').value = button.dataset.catalogCode;
      renderLcb26Conformers();
      $('#lcb26-conformer').value = button.dataset.catalogConformer;
      renderLcb26Conformers();
      $('#lcb26-catalog-dialog').close();
    }));
  }

  async function loadLcb26Catalog() {
    try {
      const response = await post('/api/pipeline', { action: 'lcb26_catalog' });
      lcb26Catalog = response.families ? response : response.pipeline?.families ? response.pipeline : response.pipeline?.presentation?.lcb26_exploitation_catalog;
      renderLcb26FamilyControls();
      renderLcb26Residues();
      renderLcb26Dialog();
      return true;
    } catch (error) {
      $('#lcb26-availability').textContent = `${locale === 'it' ? 'Errore catalogo' : 'Catalogue error'}: ${error.message}`;
      return false;
    }
  }

  function renderLcb26FamilyControls() {
    const families = Object.entries(lcb26Catalog?.families || {});
    const select = $('#lcb26-family');
    const tabs = $('.km-catalog-family-tabs');
    const selected = select.value;
    select.innerHTML = families.map(([key, value]) => (
      `<option value="${escapeHtml(key)}">${escapeHtml(familyCopy[locale][key] || value.label || key.replaceAll('_', ' '))}</option>`
    )).join('');
    tabs.innerHTML = families.map(([key, value]) => (
      `<button type="button" data-catalog-family="${escapeHtml(key)}" class="km-secondary">${escapeHtml(familyCopy[locale][key] || value.label || key.replaceAll('_', ' '))}</button>`
    )).join('');
    if (families.some(([key]) => key === selected)) select.value = selected;
    else if (families.length) select.value = families[0][0];
  }

  function translate() {
    document.documentElement.lang = locale;
    $$('[data-t]').forEach((element) => { element.textContent = text(element.dataset.t); });
    $$('.km-language button').forEach((element) => element.classList.toggle('active', element.dataset.locale === locale));
    renderNav();
    updateInputChoices();
    configureExecutionTargets();
    if (state) refresh();
    if (hessianAnalysis) renderPed();
  }

  function toast(message) {
    const element = $('#toast');
    element.textContent = message;
    element.classList.add('show');
    window.setTimeout(() => element.classList.remove('show'), 4500);
  }

  async function post(url, payload) {
    const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Matrix-Session': sessionToken }, body: JSON.stringify(payload) });
    const data = await response.json();
    if (!response.ok || data.error) throw new Error(data.error || `HTTP ${response.status}`);
    return data;
  }

  function menuState(name) { return state?.pipeline?.menus?.[name] || {}; }
  function artifact(menu, role) { return (menuState(menu).outputs || []).find((item) => item.role === role); }
  async function artifactJson(item) {
    if (!item?.artifact_id) throw new Error(`Missing ${item?.role || 'JSON'} artifact`);
    if (!artifactCache.has(item.artifact_id)) {
      const response = await fetch(`/api/artifact?artifact_id=${encodeURIComponent(item.artifact_id)}`);
      if (!response.ok) throw new Error(`Cannot read ${item.role}`);
      artifactCache.set(item.artifact_id, await response.json());
    }
    return artifactCache.get(item.artifact_id);
  }
  function openArtifact(item) {
    if (item?.artifact_id) window.open(`/inspect-artifact?artifact_id=${encodeURIComponent(item.artifact_id)}`, '_blank', 'width=1060,height=820,resizable=yes,scrollbars=yes');
  }

  function renderNav() {
    if (!$('#stage-nav')) return;
    $('#stage-nav').innerHTML = stages.filter((name) => name !== 'path' || ['molecule', 'polypeptide'].includes(problem)).map((name) => `<button class="${name === stage ? 'active' : ''}" disabled>${escapeHtml(text(stageKeys[name]))}</button>`).join('');
  }

  function canContinue() {
    const button = document.querySelector(`[data-stage-panel="${stage}"] [data-continue]`);
    if (!button) return;
    const inputReady = Array.isArray(menuState('input').outputs) && menuState('input').outputs.length > 0;
    const perceptionReady = Boolean(artifact('perception', 'sonic_diagnostics'));
    button.disabled = stage === 'input' ? !inputReady : stage === 'perception' ? !perceptionReady : false;
  }

  function showStage(next) {
    if (!stages.includes(next) || (!['molecule', 'polypeptide'].includes(problem) && next !== 'input')) return;
    stage = next;
    $('#stage-title').textContent = text(stageKeys[next]);
    $('#stage-counter').textContent = `${stages.indexOf(next) + 1} / ${stages.length}`;
    $$('[data-stage-panel]').forEach((element) => element.classList.toggle('hidden', element.dataset.stagePanel !== next));
    renderNav();
    canContinue();
    if (next === 'exploration') renderExploration();
  }

  function openStage(next) {
    const target = new URL(window.location.href);
    target.search = `?view=${encodeURIComponent(next)}`;
    window.location.assign(target.toString());
  }

  function renderInput() {
    const menu = menuState('input');
    $('#input-status').textContent = localizedMessage(menu.message);
    const depiction = artifact('input', 'depiction');
    const preview = $('#molecule-preview');
    if (depiction?.artifact_id) {
      preview.classList.remove('hidden');
      $('#preview-image').src = `/api/artifact?artifact_id=${encodeURIComponent(depiction.artifact_id)}`;
      $('#preview-text').textContent = text('acquired');
      $('#show-3d').classList.remove('hidden');
    } else {
      preview.classList.add('hidden');
      $('#preview-image').removeAttribute('src');
      $('#preview-text').textContent = '';
      $('#show-3d').classList.add('hidden');
    }
    canContinue();
  }

  function metric(label, value) { return `<div class="km-metric"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`; }

  function cartesianStatusLabel(geometry) {
    const projection = String(geometry.projection_status || '');
    const status = String(geometry.cartesian_symmetry_status || '');
    if (projection === 'AWAITING_USER_CONFIRMATION') return text('quasiSymmetry');
    if (projection === 'APPLIED' || status === 'QUASI_SYMMETRY_PROJECTED') return text('cartesianSymmetrized');
    if (projection === 'DECLINED_BY_USER') return text('cartesianRetained');
    if (status === 'EXACT_SYMMETRY') return text('exactSymmetry');
    if (status === 'C1') return text('noSymmetry');
    return '—';
  }

  function renderSonicTable() {
    const family = $('#sonic-family-filter').value;
    const query = $('#sonic-search').value.trim().toLocaleLowerCase(locale);
    const filtered = sonicCoordinates.filter((coordinate) => {
      if (family && coordinate.family !== family) return false;
      const searchable = [coordinate.identifier, coordinate.name, coordinate.family, coordinate.irrep, coordinate.local_irrep, ...(coordinate.component_terms || [])].join(' ').toLocaleLowerCase(locale);
      return !query || searchable.includes(query);
    });
    $('#sonic-table-body').innerHTML = filtered.map((coordinate) => {
      const globalIrrep = coordinate.irrep && coordinate.irrep !== 'UNASSIGNED' ? coordinate.irrep : '';
      const symmetry = sonicSymmetrized ? (globalIrrep || '—') : text('notSymmetrized');
      const terms = (coordinate.component_terms || []).map(escapeHtml).join('<br>') || '—';
      return `<tr><td><span class="km-coordinate-name">${escapeHtml(coordinate.name)}</span><span class="km-coordinate-id">${escapeHtml(coordinate.identifier)}</span></td><td>${escapeHtml(familyLabel(coordinate.family))}</td><td>${escapeHtml(symmetry)}</td><td class="km-definition">${terms}</td><td><span class="km-quality">${escapeHtml(coordinate.conditioning_status || coordinate.status || '—')}</span></td></tr>`;
    }).join('');
    $('#sonic-visible-count').textContent = `${filtered.length} / ${sonicCoordinates.length}`;
  }

  async function renderPerception() {
    const renderId = ++perceptionRenderId;
    const menu = menuState('perception');
    const oracleArtifact = artifact('perception', 'oracle_report');
    const diagnosticsArtifact = artifact('perception', 'sonic_diagnostics');
    const oracleComplete = Boolean(oracleArtifact);
    const sonicComplete = Boolean(diagnosticsArtifact);
    let awaitingCartesianDecision = false;
    $('#perception-status').textContent = localizedMessage(menu.message) || text('waiting');
    $('#perception-launch').classList.toggle('hidden', oracleComplete);
    $('#perception-run').disabled = !menuState('input').outputs?.length || menu.status === 'running';
    $('#perception-results').classList.toggle('hidden', !oracleComplete);
    $('#cartesian-symmetry-choice').classList.add('hidden');
    $('#sonic-choice').classList.add('hidden');
    $('#sonic-results').classList.toggle('hidden', !sonicComplete);
    $('#sonic-viewer-open').classList.toggle('hidden', !sonicComplete);
    canContinue();
    if (!oracleComplete) return;
    try {
      const oracle = await artifactJson(oracleArtifact);
      const diagnostics = sonicComplete ? await artifactJson(diagnosticsArtifact) : null;
      if (renderId !== perceptionRenderId) return;
      const geometry = oracle.geometry || {};
      const effectivePointGroup = String(geometry.point_group || 'C1');
      const geometryHasSymmetry = !['', 'C1', 'UNKNOWN'].includes(effectivePointGroup.toUpperCase());
      awaitingCartesianDecision = geometry.projection_status === 'AWAITING_USER_CONFIRMATION';
      $('#cartesian-symmetry-choice').classList.toggle('hidden', !awaitingCartesianDecision || menu.status === 'running');
      $('#sonic-choice').classList.toggle('hidden', awaitingCartesianDecision || sonicComplete || menu.status === 'running');
      $('#sonic-build-symmetric').classList.toggle('hidden', !geometryHasSymmetry);
      $('#sonic-choice-message').textContent = geometryHasSymmetry
        ? text('sonicEffectiveSymmetry').replace('{group}', effectivePointGroup)
        : text('sonicC1');
      $('#cartesian-symmetry-retain').disabled = menu.status === 'running';
      $('#cartesian-symmetry-apply').disabled = menu.status === 'running';
      if (awaitingCartesianDecision) {
        const threshold = Number(geometry.symmetrization_required_threshold_angstrom || 0).toPrecision(6);
        $('#cartesian-symmetry-message').textContent = text('cartesianSymmetryMessage')
          .replace('{group}', geometry.point_group || '—').replace('{threshold}', threshold);
      }
      const topology = oracle.topology || {};
      const atoms = Number(geometry.atom_count || 0);
      sonicCoordinates = Array.isArray(diagnostics?.coordinates) ? diagnostics.coordinates : [];
      sonicSymmetrized = sonicCoordinates.length > 0 && sonicCoordinates.every((coordinate) => coordinate.irrep && coordinate.irrep !== 'UNASSIGNED');
      $('#oracle-summary').innerHTML = [
        metric(text('atoms'), atoms || '—'), metric(text('nonredundant'), atoms > 1 ? 3 * atoms - 6 : 0), metric(text('pointGroup'), geometry.point_group || '—'),
        metric(text('cartesianStatus'), cartesianStatusLabel(geometry)), metric(text('rings'), topology.ring_count ?? '—'), metric(text('bonds'), topology.bond_count ?? '—'), metric(text('sonicCount'), diagnostics ? (diagnostics.coordinate_count ?? sonicCoordinates.length) : '—')
      ].join('');
      if (!diagnostics) return;
      $('#sonic-rank').textContent = `${sonicCoordinates.length} ${text('sonicRank')}`;
      const counts = sonicCoordinates.reduce((result, coordinate) => { result[coordinate.family] = (result[coordinate.family] || 0) + 1; return result; }, {});
      $('#sonic-family-summary').innerHTML = Object.entries(counts).map(([name, count]) => `<span class="km-family-chip">${escapeHtml(familyLabel(name))} <strong>${count}</strong></span>`).join('');
      const families = Object.keys(counts);
      const currentFamily = $('#sonic-family-filter').value;
      $('#sonic-family-filter').innerHTML = `<option value="">${escapeHtml(text('allFamilies'))}</option>${families.map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(familyLabel(name))} (${counts[name]})</option>`).join('')}`;
      if (families.includes(currentFamily)) $('#sonic-family-filter').value = currentFamily;
      renderSonicTable();
    } catch (error) {
      if (renderId === perceptionRenderId) {
        $('#perception-results').classList.add('hidden');
        $('#perception-status').textContent = `Error: ${error.message}`;
      }
    }
  }

  async function renderExploration() {
    const menu = menuState('exploration');
    const classification = state?.presentation?.sonic_classification || {};
    const plan = state?.presentation?.exploration_plan || null;
    let coordinates = Array.isArray(classification.coordinates) ? classification.coordinates : [];
    if (!coordinates.length) {
      const diagnostic = artifact('perception', 'sonic_diagnostics');
      if (diagnostic) {
        try {
          const payload = await artifactJson(diagnostic);
          coordinates = (payload.coordinates || []).map((item) => ({
            label: item.identifier || item.name || item.label,
            classification: 'soft',
            rationale: item.name || item.family || ''
          })).filter((item) => item.label);
        } catch (_) { /* the status below remains actionable */ }
      }
    }
    const container = $('#exploration-coordinates');
    if (!coordinates.length) {
      container.innerHTML = `<p class="km-muted">${escapeHtml(localizedMessage(menu.message) || (locale === 'it' ? 'Attendere le coordinate SONIC verificate da ORACLE/SMITH.' : 'Waiting for verified ORACLE/SMITH SONIC coordinates.'))}</p>`;
    } else {
      const planByLabel = new Map((plan?.hard_dihedrals || []).map((item) => [item.label, item.basin_values_degrees || []]));
      container.innerHTML = `<div class="km-exploration-heading"><span>${escapeHtml(locale === 'it' ? 'Diedro' : 'Dihedral')}</span><span>${escapeHtml(locale === 'it' ? 'Classe KEYMAKER' : 'KEYMAKER class')}</span><span>${escapeHtml(locale === 'it' ? 'Valori hard (gradi)' : 'Hard values (degrees)')}</span></div>` + coordinates.map((item) => {
        const label = String(item.label);
        const classificationValue = plan ? (item.classification || 'soft') : (item.classification === 'hard' ? 'hard' : 'soft');
        const values = planByLabel.get(label) || [];
        return `<div class="km-exploration-row"><strong>${escapeHtml(label)}</strong><select data-exploration-class="${escapeHtml(label)}"><option value="soft" ${classificationValue === 'soft' ? 'selected' : ''}>soft</option><option value="hard" ${classificationValue === 'hard' ? 'selected' : ''}>hard</option></select><input data-exploration-values="${escapeHtml(label)}" value="${escapeHtml(values.join(', '))}" placeholder="-60, 60, 180" /></div>`;
      }).join('');
    }
    const hasCoordinates = coordinates.length > 0;
    const classified = classification.status === 'confirmed';
    $('#exploration-classify').disabled = !hasCoordinates || Boolean(plan);
    $('#exploration-configure').disabled = !classified || Boolean(plan);
    $('#exploration-launch').disabled = !plan;
    const archive = artifact('exploration', 'ensemble') || artifact('exploration', 'exploration_archive');
    $('#exploration-analyze').disabled = !archive;
    $('#exploration-plan-status').textContent = plan
      ? `${locale === 'it' ? 'KEYMAKER: ' : 'KEYMAKER: '}${plan.basin_count} ${locale === 'it' ? 'bacini hard pronti; CYPHER riceverà i medoidi.' : 'hard basins ready; CYPHER will receive the medoids.'}`
      : localizedMessage(menu.message);
    renderMedoidGallery();
  }

  function renderMedoidGallery() {
    const container = $('#exploration-medoids');
    if (!container) return;
    const medoids = explorationAnalysis?.medoids || [];
    if (!medoids.length) {
      container.innerHTML = '';
      return;
    }
    container.innerHTML = `<h3>${escapeHtml(locale === 'it' ? `Medoidi finali prima di L0 (${medoids.length})` : `Final medoids before L0 (${medoids.length})`)}</h3>` + medoids.map((medoid) => {
      const svg = String(medoid.depiction_svg || '');
      const image = svg ? `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}` : '';
      return `<article class="km-medoid-card"><div class="km-medoid-image">${image ? `<img src="${image}" alt="Medoid cluster ${medoid.cluster + 1}" />` : '<span>2D unavailable</span>'}</div><div><strong>${escapeHtml(locale === 'it' ? `Medoid ${medoid.cluster + 1}` : `Medoid ${medoid.cluster + 1}`)}</strong><small>${escapeHtml(locale === 'it' ? `campioni: ${medoid.population} · indice: ${medoid.sample_index} · energia GA: ${Number(medoid.energy).toFixed(6)}` : `population: ${medoid.population} · index: ${medoid.sample_index} · GA energy: ${Number(medoid.energy).toFixed(6)}`)}</small></div></article>`;
    }).join('');
  }

  function refresh() {
    renderInput();
    renderPerception();
    if (stage === 'exploration') renderExploration();
    if (stage === 'exploitation') renderExploitation();
  }

  function updateQmChoices() {
    const program = $('#qm-program').value.toLowerCase();
    const nativeSupported = ['gdv', 'orca', 'xtb', 'mrcc', 'et'].includes(program);
    $('#qm-optimizer').options[1].disabled = !nativeSupported;
    if (!nativeSupported && $('#qm-optimizer').value === 'native') $('#qm-optimizer').value = 'link';
    const optimizer = $('#qm-optimizer').value;
    const backend = (state?.system?.backends || []).find((item) => item.key === program);
    const turbomoleHosts = new Set(backend?.remote_machines || []);
    const mustChooseTurbomoleHost = program === 'turbomole' && turbomoleHosts.size > 1;
    Array.from($('#qm-machine').options).forEach((option) => {
      option.disabled = mustChooseTurbomoleHost
        ? !turbomoleHosts.has(option.value)
        : false;
    });
    $('#xtb-model-row').classList.toggle('hidden', program !== 'xtb');
    $('#qm-method-row').classList.toggle('hidden', program === 'nwchem');
    $('#nwchem-method-row').classList.toggle('hidden', program !== 'nwchem');
    $('#nwchem-basis-row').classList.toggle('hidden', program !== 'nwchem');
    $('#gdv-coordinate-row').classList.toggle('hidden', !(program === 'gdv' && optimizer === 'native'));
    const hessianSelector = $('#qm-initial-hessian-mode');
    const previousHessianMode = hessianSelector.value;
    const hessianChoices = optimizer === 'native' && program === 'gdv'
      ? [
          ['program_default', locale === 'en' ? 'QM-program default' : 'Default del programma QM'],
          ['calc_fc', 'CalcFC'],
          ['calc_hffc', 'CalcHFFC'],
          ['read_fc', 'ReadFC'],
        ]
      : optimizer === 'native'
        ? [['program_default', locale === 'en' ? 'QM-program default' : 'Default del programma QM']]
        : [
          ['protocol_default', locale === 'en' ? 'Current automatic protocol' : 'Protocollo automatico corrente'],
          ['optimizer_default', locale === 'en' ? 'LINK internal default' : 'Default interno di LINK'],
          ['seed', locale === 'en' ? 'Explicit lower-level calculation' : 'Calcolo esplicito a un altro livello'],
          ['file', locale === 'en' ? 'Import from file' : 'Importa da file'],
        ];
    hessianSelector.replaceChildren(...hessianChoices.map(([value, label]) => {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = label;
      return option;
    }));
    hessianSelector.value = hessianChoices.some(([value]) => value === previousHessianMode)
      ? previousHessianMode
      : hessianChoices[0][0];
    const hessianMode = hessianSelector.value;
    $('#qm-initial-hessian-seed-options').classList.toggle('hidden', !(optimizer === 'link' && hessianMode === 'seed'));
    $('#qm-initial-hessian-file-options').classList.toggle('hidden', !(optimizer === 'link' && hessianMode === 'file'));
    const labels = locale === 'en'
      ? ['LINK · call the QM backend at every iteration', 'Native QM-program optimizer']
      : ['LINK · chiamata QM a ogni iterazione', 'Ottimizzatore nativo del programma QM'];
    $('#qm-optimizer').options[0].textContent = labels[0];
    $('#qm-optimizer').options[1].textContent = labels[1];
    const gdvLabels = locale === 'en'
      ? ['Native redundant internal coordinates', 'SONIC · ReadAllGIC']
      : ['Coordinate interne ridondanti native', 'SONIC · ReadAllGIC'];
    $('#gdv-coordinates').options[0].textContent = gdvLabels[0];
    $('#gdv-coordinates').options[1].textContent = gdvLabels[1];
    $('#qm-machine').options[0].textContent = mustChooseTurbomoleHost
      ? (locale === 'en' ? 'Choose TURBOMOLE host' : 'Scegli host TURBOMOLE')
      : (locale === 'en' ? 'Automatic' : 'Automatica');
    $('#qm-machine').options[1].textContent = locale === 'en' ? 'Local' : 'Locale';
  }

  function updateCompositeChoices() {
    const method = $('#qm-composite-method').value;
    const composite = Boolean(method);
    const implementationSelector = $('#qm-composite-implementation');
    const previousImplementation = implementationSelector.value;
    const implementationOptions = {
      'l2-mp2': [['G16.C02 (default)', 'g16-c02'], ['CFOUR · analytic', 'analytic-cfour'], ['MOLPRO · analytic', 'analytic-molpro']],
      'l2-f12': [['ORCA (default)', 'canonical-orca'], ['MOLPRO · CCSD(T*)-F12b', 'canonical-molpro']],
      'pl2-f12': [['DLPNO · ORCA (default)', 'dlpno-orca'], ['PNO · MOLPRO', 'pno-molpro']],
    }[method] || [];
    implementationSelector.innerHTML = implementationOptions.map(([label, value]) =>
      `<option value="${value}">${label}</option>`
    ).join('');
    if (implementationOptions.some(([, value]) => value === previousImplementation)) {
      implementationSelector.value = previousImplementation;
    }
    $('#qm-composite-implementation-row').classList.toggle('hidden', implementationOptions.length === 0);
    const implementation = implementationSelector.value;
    let program = '';
    if (['pcs2-molpro', 'l2-lite-f12-molpro', 'pl2-lite-mp2-molpro', 'pl2-lite-f12-molpro', 'l2-lite-db-molpro', 'pl2-lite-db-molpro'].includes(method)) program = 'molpro';
    if (method === 'fl2') program = 'molpro';
    if (method === 'pl2-mp2') program = 'orca';
    if (method === 'l2-mp2') program = implementation === 'analytic-cfour' ? 'cfour' : implementation === 'analytic-molpro' ? 'molpro' : 'g16';
    if (method === 'l2-f12') program = implementation === 'canonical-molpro' ? 'molpro' : 'orca';
    if (method === 'pl2-f12') program = implementation === 'pno-molpro' ? 'molpro' : 'orca';
    if (program && Array.from($('#qm-program').options).some((option) => option.value === program)) {
      $('#qm-program').value = program;
    }
    $('#qm-program').disabled = composite;
    $('#qm-method').disabled = composite;
    $('#qm-optimizer').value = 'link';
    $('#qm-optimizer').disabled = composite;
    $('#qm-coordinate-scope').value = 'full';
    $('#qm-coordinate-scope').disabled = composite;
    const analyticComposite = method === 'l2-mp2' && ['analytic-cfour', 'analytic-molpro'].includes(implementation);
    $('#qm-gradient').value = composite ? (analyticComposite ? 'analytic' : 'hybrid') : $('#qm-gradient').value;
    $('#qm-gradient').disabled = composite;
    $('#qm-gradient-step').value = composite ? '0.001' : $('#qm-gradient-step').value;
    $('#qm-gradient-step').disabled = composite;
    $('#qm-gradient-stencil').value = composite ? 'forward' : $('#qm-gradient-stencil').value;
    $('#qm-gradient-stencil').disabled = composite;
    $('#qm-freeze-core').checked = composite ? false : $('#qm-freeze-core').checked;
    $('#qm-freeze-core').disabled = composite;
    updateQmChoices();
  }

  function configureQmBackends() {
    const selector = $('#qm-program');
    const current = selector.value;
    const supported = new Set(['gdv', 'gaussian', 'g16', 'orca', 'nwchem', 'turbomole', 'molpro', 'cfour', 'xtb', 'mrcc', 'et', 'matrix-gfn2', 'pyscf', 'pyfock']);
    const available = (state?.system?.backends || []).filter(
      (item) => item.available && supported.has(item.key),
    );
    selector.replaceChildren();
    available.forEach((backend) => {
      const option = document.createElement('option');
      option.value = backend.key;
      option.textContent = backend.label;
      selector.appendChild(option);
    });
    if (Array.from(selector.options).some((option) => option.value === current)) {
      selector.value = current;
    }
    updateQmChoices();
    updateCompositeChoices();
  }

  function configureExecutionTargets() {
    const selector = $('#qm-machine');
    const selected = selector.value;
    selector.replaceChildren();
    const automatic = document.createElement('option');
    automatic.value = 'auto';
    automatic.textContent = locale === 'en' ? 'Automatic' : 'Automatica';
    selector.appendChild(automatic);
    executionTargets.forEach((target) => {
      const option = document.createElement('option');
      option.value = target.kind === 'local' ? 'local' : target.name;
      option.dataset.kind = target.kind;
      option.textContent = target.kind === 'local'
        ? (locale === 'en' ? 'Local' : 'Locale')
        : `${target.name} · ${target.host}`;
      selector.appendChild(option);
    });
    if (Array.from(selector.options).some((option) => option.value === selected)) selector.value = selected;
  }

  function renderExploitation() {
    const menu = menuState('exploitation');
    const input = artifact('exploitation', 'qm_input');
    const output = artifact('exploitation', 'qm_output');
    $('#qm-status').textContent = localizedMessage(menu.message);
    $('#qm-open-input').disabled = !input;
    $('#qm-launch').disabled = !input || ['queued', 'running'].includes(menu.status);
    $('#qm-open-output').disabled = !output;
    $('#hessian-analysis-open').classList.toggle('hidden', !artifact('exploitation', 'final_hessian'));
    const job = state?.operations?.qm_statuses?.exploitation || state?.operations?.jobs?.exploitation || null;
    const jobStatus = String(job?.status || '');
    $('#qm-pause').disabled = jobStatus !== 'running';
    $('#qm-resume').disabled = jobStatus !== 'paused';
    $('#qm-cancel').disabled = !['queued', 'running', 'paused'].includes(jobStatus);
    $('#qm-restart').disabled = !['complete', 'failed', 'cancelled', 'interrupted'].includes(jobStatus);
    const target = job?.execution_target || {};
    const resourceText = [job?.resources?.cpu_cores ? `${job.resources.cpu_cores} CPU` : '', job?.resources?.memory_gb ? `${job.resources.memory_gb} GB` : ''].filter(Boolean).join(' · ') || '—';
    $('#qm-live-status').innerHTML = job
      ? `<div class="km-qm-status-grid"><div><span>${escapeHtml(text('qmJob'))}</span><strong>${escapeHtml(job.job_id || '—')}</strong></div><div><span>${escapeHtml(text('qmPhase'))}</span><strong>${escapeHtml(job.phase || job.node_id || job.status || '—')}</strong></div><div><span>${escapeHtml(text('qmBackend'))}</span><strong>${escapeHtml(job.backend || job.program || '—')}</strong></div><div><span>${escapeHtml(text('qmTarget'))}</span><strong>${escapeHtml(target.name || target.host || target.kind || 'local')}</strong></div><div><span>${escapeHtml(text('qmResources'))}</span><strong>${escapeHtml(resourceText)}</strong></div></div><div id="qm-progress-label"></div><progress id="qm-progress" max="1" value="0"></progress><div id="qm-metrics" class="km-qm-metrics"></div><div id="qm-events" class="km-qm-events"></div>`
      : `<div class="km-qm-empty">${escapeHtml(text('qmNoJob'))}</div>`;
    const current = Number(job?.progress?.current ?? job?.progress_current ?? 0);
    const total = Number(job?.progress?.total ?? job?.progress_total ?? 0);
    const progress = $('#qm-progress');
    const progressLabel = $('#qm-progress-label');
    $('#qm-live-status').setAttribute('role', 'status');
    progress.setAttribute('aria-label', locale === 'it' ? 'Avanzamento coordinativo del job QM' : 'QM job coordination progress');
    progress.classList.toggle('km-progress-indeterminate', !(total > 0));
    if (total > 0) { progress.max = total; progress.value = Math.min(current, total); } else { progress.removeAttribute('value'); }
    progressLabel.textContent = job ? `${job.progress?.detail || job.progress_detail || job.message || job.status || ''}${total > 0 ? ` · ${current}/${total}` : ''}` : '';
    const heartbeatAge = job?.heartbeat_at_utc ? Math.max(0, (Date.now() - Date.parse(job.heartbeat_at_utc)) / 1000) : null;
    const heartbeatStale = heartbeatAge !== null && Number.isFinite(heartbeatAge) && heartbeatAge > 120 && ['queued', 'running', 'paused'].includes(String(job?.status || ''));
    $('#qm-status').classList.toggle('km-qm-stale', heartbeatStale);
    if (heartbeatStale) $('#qm-status').textContent = `${$('#qm-status').textContent} · monitor senza heartbeat da ${Math.round(heartbeatAge)} s`;
    const metrics = job?.metrics && typeof job.metrics === 'object' ? Object.entries(job.metrics).filter(([, value]) => value !== null && value !== undefined && value !== '') : [];
    $('#qm-metrics').innerHTML = metrics.length
      ? metrics.map(([key, value]) => `<span><small>${escapeHtml(String(key).replaceAll('_', ' '))}</small><strong>${escapeHtml(String(value))}</strong></span>`).join('')
      : '';
    const telemetryRecords = Array.isArray(job?.telemetry?.records) ? job.telemetry.records : [];
    const telemetryEvents = telemetryRecords.map((record) => ({
      at_utc: record.emitted_at_utc,
      phase: record.phase,
      message: record.detail,
    }));
    const events = [...(Array.isArray(job?.events) ? job.events : []), ...telemetryEvents].slice(-8).reverse();
    $('#qm-events').innerHTML = events.length
      ? events.map((event) => `<div><time>${escapeHtml(String(event.at_utc || ''))}</time><strong>${escapeHtml(String(event.phase || ''))}</strong><span>${escapeHtml(String(event.message || ''))}</span></div>`).join('')
      : '';
    let artifactPanel = $('#qm-artifacts');
    if (!artifactPanel) { artifactPanel = document.createElement('div'); artifactPanel.id = 'qm-artifacts'; artifactPanel.className = 'km-qm-artifacts'; $('#qm-live-status').appendChild(artifactPanel); }
    const artifactAvailability = job?.artifact_availability && typeof job.artifact_availability === 'object' ? Object.entries(job.artifact_availability) : [];
    artifactPanel.innerHTML = artifactAvailability.map(([name, item]) => `<span class="${item.available ? 'available' : 'missing'}"><strong>${escapeHtml(name)}</strong> ${item.available ? '✓' : '—'}</span>`).join('');
    let logPanel = $('#qm-log-tail');
    if (!logPanel) { logPanel = document.createElement('pre'); logPanel.id = 'qm-log-tail'; logPanel.className = 'km-qm-log-tail'; $('#qm-live-status').appendChild(logPanel); }
    const log = state?.operations?.qm_logs?.exploitation;
    logPanel.textContent = log?.available ? log.text : '';
    let provenancePanel = $('#qm-provenance');
    if (!provenancePanel) { provenancePanel = document.createElement('small'); provenancePanel.id = 'qm-provenance'; provenancePanel.className = 'km-qm-provenance'; $('#qm-live-status').appendChild(provenancePanel); }
    const provenance = job?.provenance || {};
    const verification = job?.verification || {};
    provenancePanel.textContent = provenance.request_sha256
      ? `input sha256: ${provenance.request_sha256} · verifica: ${verification.declared ? (verification.valid ? 'OK' : 'fallita') : 'non dichiarata'}`
      : '';
    let resultPanel = $('#qm-result-summary');
    if (!resultPanel) { resultPanel = document.createElement('div'); resultPanel.id = 'qm-result-summary'; resultPanel.className = 'km-qm-result-summary'; $('#qm-live-status').appendChild(resultPanel); }
    const terminal = ['complete', 'failed', 'cancelled', 'interrupted'].includes(String(job?.status || ''));
    resultPanel.innerHTML = terminal
      ? `<strong>stato operativo: ${escapeHtml(String(job.operational_state || job.status))}</strong><span>artefatti dichiarati: ${Object.keys(job.artifacts || {}).length}</span>`
      : '';
    updateQmChoices();
  }

  function drawHeatmap(canvas, matrix) {
    const context = canvas.getContext('2d');
    const size = Array.isArray(matrix) ? matrix.length : 0;
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (!size) return;
    let scale = 0;
    matrix.forEach((row) => row.forEach((value) => { scale = Math.max(scale, Math.abs(Number(value) || 0)); }));
    scale = scale || 1;
    const cell = canvas.width / size;
    matrix.forEach((row, y) => row.forEach((raw, x) => {
      const value = Math.max(-1, Math.min(1, (Number(raw) || 0) / scale));
      const intensity = Math.round(245 - 175 * Math.abs(value));
      context.fillStyle = value >= 0 ? `rgb(${intensity},${intensity},245)` : `rgb(245,${intensity},${intensity})`;
      context.fillRect(x * cell, y * cell, Math.ceil(cell), Math.ceil(cell));
    }));
  }

  function renderPed() {
    if (!hessianAnalysis) return;
    const threshold = Math.max(0, Number($('#ped-threshold').value) || 0);
    const labels = hessianAnalysis.ped?.labels || [];
    const values = hessianAnalysis.ped?.values || [];
    const frequencies = hessianAnalysis.frequencies_cm || [];
    $('#ped-by-mode').innerHTML = frequencies.map((frequency, mode) => {
      const modeContributions = labels.map((label, coordinate) => ({ label, value: Number(values[coordinate]?.[mode] || 0) }));
      const maximum = Math.max(0, ...modeContributions.map((item) => item.value));
      const cutoff = maximum * threshold / 100;
      const contributions = modeContributions
        .filter((item) => item.value > 0 && item.value >= cutoff)
        .sort((left, right) => right.value - left.value);
      const rows = contributions.length
        ? contributions.map((item) => `<li><span>${escapeHtml(item.label)}</span><strong>${item.value.toFixed(2)}%</strong></li>`).join('')
        : `<li><span>—</span></li>`;
      return `<article class="km-ped-mode"><h4>${escapeHtml(text('mode'))} ${mode + 1} · ${Number(frequency).toFixed(2)} cm⁻¹</h4><ul>${rows}</ul></article>`;
    }).join('');
  }

  function renderHessianAnalysis(analysis) {
    hessianAnalysis = analysis;
    drawHeatmap($('#cartesian-heatmap'), analysis.cartesian?.matrix || []);
    drawHeatmap($('#sonic-heatmap'), analysis.sonic?.matrix || []);
    $('#frequency-list').innerHTML = (analysis.frequencies_cm || []).map((frequency, index) => `<span><strong>${index + 1}</strong> ${Number(frequency).toFixed(2)} cm⁻¹</span>`).join('');
    renderPed();
    $('#hessian-analysis-status').textContent = `${analysis.cartesian?.dimension || 0} × ${analysis.cartesian?.dimension || 0} Cartesian · ${analysis.sonic?.dimension || 0} × ${analysis.sonic?.dimension || 0} SONIC`;
    $('#hessian-analysis-content').classList.remove('hidden');
  }

  let exploitationPoll = 0;
  function pollExploitation() {
    window.clearTimeout(exploitationPoll);
    exploitationPoll = window.setTimeout(async () => {
      try {
        state = await post('/api/pipeline', { action: 'refresh', menu: 'exploitation' });
        refresh();
        if (['queued', 'running'].includes(menuState('exploitation').status)) pollExploitation();
      } catch (error) { $('#qm-status').textContent = `Error: ${error.message}`; }
    }, 1200);
  }

  async function pipeline(payload) {
    state = await post('/api/pipeline', payload);
    refresh();
    return state;
  }

  async function launchAuthorizedBackground(menu, command = []) {
    state = await post('/api/pipeline', { action: 'launch_background', menu, command });
    refresh();
    const pending = state?.presentation?.pending_calculation_launches?.[menu];
    if (!pending) return state;
    const summary = Array.isArray(pending.summary) ? pending.summary.join('\n') : '';
    const prompt = locale === 'it'
      ? `Autorizzare questo piano di calcolo esatto?\n\n${summary}`
      : `Authorize this exact calculation plan?\n\n${summary}`;
    if (!window.confirm(prompt)) return state;
    state = await post('/api/pipeline', {
      action: 'launch_background',
      menu,
      command,
      approved_plan_sha256: pending.plan_sha256,
    });
    refresh();
    return state;
  }

  $$('.km-language button').forEach((button) => button.addEventListener('click', async () => {
    locale = button.dataset.locale;
    localStorage.setItem('keymaker-locale', locale);
    try { state = await post('/api/locale', { locale }); } catch (_) {}
    translate();
  }));

  $$('.km-choice[data-problem]').forEach((button) => button.addEventListener('click', () => {
    problem = button.dataset.problem;
    if (problem === 'fragments') {
      toast(locale === 'it' ? 'Il percorso Fragments sarà aggiunto nella release dedicata.' : 'The Fragments path will be added in its dedicated release.');
      return;
    }
    $('#polypeptide-builder').classList.toggle('hidden', problem !== 'polypeptide');
    $('#input-form').classList.toggle('hidden', problem === 'polypeptide');
    if (problem === 'polypeptide' && !$('#peptide-residue-rows').children.length) renderPeptideRows();
    $('#problem-screen').classList.add('hidden');
    $('#workflow-screen').classList.remove('hidden');
    showStage('input');
  }));

  function renderPeptideRows() {
    const count = Math.max(1, Math.min(100, Number.parseInt($('#peptide-count').value, 10) || 1));
    $('#peptide-count').value = count;
    const codes = ['ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE','LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'];
    const options = codes.map((code) => `<option value="${code}">${code}</option>`).join('');
    $('#peptide-residue-rows').innerHTML = `<table><thead><tr><th>#</th><th>${text('residue')}</th><th>${text('phi')}</th><th>${text('psi')}</th><th>${text('chi')}</th><th>ω</th></tr></thead><tbody>${Array.from({ length: count }, (_, index) => `<tr><td>${index + 1}</td><td><select data-peptide-residue>${options}</select></td><td><input data-peptide-phi type="number" step="1" value="-180" /></td><td><input data-peptide-psi type="number" step="1" value="180" /></td><td><input data-peptide-chi type="text" placeholder="χ1,χ2" /></td><td><input data-peptide-omega type="number" step="1" value="180" disabled /></td></tr>`).join('')}</tbody></table>`;
    $$('#peptide-residue-rows [data-peptide-residue]').forEach((select) => select.addEventListener('change', () => {
      select.closest('tr').querySelector('[data-peptide-omega]').disabled = select.value !== 'PRO';
    }));
  }

  $('#peptide-generate').addEventListener('click', renderPeptideRows);
  $('#peptide-count').addEventListener('change', renderPeptideRows);
  $('#peptide-build').addEventListener('click', async () => {
    const status = $('#peptide-status');
    const rows = $$('#peptide-residue-rows tbody tr');
    if (!rows.length) renderPeptideRows();
    const sequence = $$('#peptide-residue-rows [data-peptide-residue]').map((node) => node.value);
    const backbone_angles = {};
    rows.forEach((row, index) => {
      backbone_angles[index + 1] = { phi: Number(row.querySelector('[data-peptide-phi]').value), psi: Number(row.querySelector('[data-peptide-psi]').value), omega: Number(row.querySelector('[data-peptide-omega]').value || 180) };
      const chi = row.querySelector('[data-peptide-chi]').value.trim();
      if (chi) backbone_angles[index + 1].chi = chi;
    });
    status.textContent = locale === 'it' ? 'Costruzione ORACLE in corso…' : 'ORACLE construction in progress…';
    try {
      const built = await post('/api/build-peptide', { sequence, backbone_angles, conformation: 'custom', n_terminus: $('#peptide-n-terminus').value, c_terminus: $('#peptide-c-terminus').value });
      const output = built.peptide?.output_xyz;
      if (!output) throw new Error(locale === 'it' ? 'ORACLE non ha restituito la geometria del polipeptide.' : 'ORACLE did not return the polypeptide geometry.');
      // Re-enter the normal INPUT pipeline so SWITCH regenerates the 2-D
      // depiction and replaces the previous molecule preview.
      await pipeline({ action: 'input', source_type: 'XYZ', source: output, program: '', molecule_count: 1, species: [], geometry_level: 'C5', geometry_quality: 'auto', charge: Number($('#input-charge').value), multiplicity: Number($('#input-multiplicity').value), open_in_avogadro: false });
      status.textContent = locale === 'it' ? 'Polipeptide costruito e validato.' : 'Polypeptide built and validated.';
    } catch (error) { status.textContent = `${locale === 'it' ? 'Errore' : 'Error'}: ${error.message}`; }
  });

  $('#input-type').addEventListener('change', updateInputChoices);
  $('#lcb26-open-catalog').addEventListener('click', async () => {
    if (!lcb26Catalog && !(await loadLcb26Catalog())) return;
    catalogDialogFamily = $('#lcb26-family').value || 'amino_acids';
    renderLcb26Dialog();
    $('#lcb26-catalog-dialog').showModal();
  });
  $('#lcb26-catalog-close').addEventListener('click', () => $('#lcb26-catalog-dialog').close());
  $('.km-catalog-family-tabs').addEventListener('click', (event) => {
    const button = event.target.closest('[data-catalog-family]');
    if (!button) return;
    catalogDialogFamily = button.dataset.catalogFamily;
    renderLcb26Dialog();
  });
  $('#lcb26-family').addEventListener('change', renderLcb26Residues);
  $('#lcb26-residue').addEventListener('change', renderLcb26Conformers);
  $('#lcb26-conformer').addEventListener('change', renderLcb26Conformers);

  $('#input-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const status = $('#input-status');
    // Never leave a previous molecule visible while a new acquisition is
    // pending or has failed.  The backend may reject the new source before it
    // can replace the input artifacts.
    $('#molecule-preview').classList.add('hidden');
    $('#preview-image').removeAttribute('src');
    $('#preview-text').textContent = '';
    $('#show-3d').classList.add('hidden');
    status.textContent = locale === 'it' ? 'Acquisizione in corso…' : 'Acquiring…';
    try {
      if ($('#input-type').value === 'LCB26_CATALOG') {
        const family = $('#lcb26-family').value;
        const threeLetter = $('#lcb26-residue').value;
        const conformer = $('#lcb26-conformer').value;
        const requestedLevel = $('#lcb26-level').value;
        let requestResponse = await post('/api/pipeline', {
          action: 'lcb26_exploitation', family, three_letter: threeLetter,
        });
        let request = requestResponse.pipeline || requestResponse;
        const selected = request.artifacts?.find((item) => item.conformer === conformer);
        let source = selected?.levels?.[requestedLevel];
        let usedFallback = false;
        if (!source) {
          requestResponse = await post('/api/pipeline', {
            action: 'lcb26_exploitation', family, three_letter: threeLetter,
            materialize_root: `${state?.base_dir || ''}/lcb26-fallbacks`,
          });
          request = requestResponse.pipeline || requestResponse;
          const fallback = request.fallback_materialization?.artifacts?.find((item) => item.conformer === conformer);
          source = fallback?.seed_xyzin;
          usedFallback = true;
        }
        if (!source) throw new Error(locale === 'it' ? 'Geometria catalogo non disponibile.' : 'Catalogue geometry is unavailable.');
        state = await pipeline({ action: 'input', source_type: 'XYZ', source, program: '', molecule_count: 1, species: [], geometry_level: usedFallback ? 'SEED' : requestedLevel, geometry_quality: usedFallback ? 'auto' : 'GOOD', charge: Number($('#input-charge').value), multiplicity: Number($('#input-multiplicity').value), open_in_avogadro: false });
        status.textContent = usedFallback
          ? (locale === 'it' ? `Selezionato ${threeLetter} ${conformer}: fallback pronto.` : `Selected ${threeLetter} ${conformer}: fallback ready.`)
          : (locale === 'it' ? `Selezionato ${threeLetter} ${conformer} · ${requestedLevel}.` : `Selected ${threeLetter} ${conformer} · ${requestedLevel}.`);
      } else {
        state = await pipeline({ action: 'input', source_type: $('#input-type').value, source: $('#input-source').value, program: $('#input-program').value, molecule_count: 1, species: [], geometry_level: 'unknown', geometry_quality: $('#input-type').value === 'SMILES' ? 'auto' : $('#input-quality').value, charge: Number($('#input-charge').value), multiplicity: Number($('#input-multiplicity').value), open_in_avogadro: false });
      }
    } catch (error) { status.textContent = `Error: ${error.message}`; }
  });

  $('#show-3d').addEventListener('click', async () => {
    const geometry = artifact('input', 'system_geometry');
    if (!geometry?.path) return;
    try { await post('/api/pipeline', { action: 'open_3d', path: geometry.path }); } catch (error) { toast(error.message); }
  });

  let perceptionTimer = null;
  function pollPerception() {
    if (perceptionTimer) clearInterval(perceptionTimer);
    perceptionTimer = setInterval(async () => {
      try {
        state = await pipeline({ action: 'refresh', menu: 'perception' });
        const status = menuState('perception').status;
        if (['complete', 'failed', 'blocked'].includes(status)) { clearInterval(perceptionTimer); perceptionTimer = null; }
      } catch (error) {
        $('#perception-status').textContent = `Error: ${error.message}`;
        clearInterval(perceptionTimer); perceptionTimer = null;
      }
    }, 1000);
  }

  $('#perception-run').addEventListener('click', async () => {
    const button = $('#perception-run');
    button.disabled = true;
    try {
      await pipeline({ action: 'prepare', menu: 'perception', options: { phase: 'oracle', cartesian_symmetry_decision: 'inspect' } });
      await launchAuthorizedBackground('perception');
      pollPerception();
    } catch (error) { $('#perception-status').textContent = `Error: ${error.message}`; }
  });

  async function resolveCartesianSymmetry(decision) {
    $('#cartesian-symmetry-retain').disabled = true;
    $('#cartesian-symmetry-apply').disabled = true;
    try {
      await pipeline({ action: 'prepare', menu: 'perception', options: { phase: 'oracle', cartesian_symmetry_decision: decision } });
      await launchAuthorizedBackground('perception');
      pollPerception();
    } catch (error) {
      $('#perception-status').textContent = `Error: ${error.message}`;
      $('#cartesian-symmetry-retain').disabled = false;
      $('#cartesian-symmetry-apply').disabled = false;
    }
  }
  $('#cartesian-symmetry-retain').addEventListener('click', () => resolveCartesianSymmetry('retain'));
  $('#cartesian-symmetry-apply').addEventListener('click', () => resolveCartesianSymmetry('apply'));

  async function buildSonic(symmetrize) {
    $('#sonic-build-plain').disabled = true;
    $('#sonic-build-symmetric').disabled = true;
    try {
      await pipeline({ action: 'prepare', menu: 'perception', options: { phase: 'smith', symmetrize_sonic: Boolean(symmetrize) } });
      await launchAuthorizedBackground('perception');
      pollPerception();
    } catch (error) {
      $('#perception-status').textContent = `Error: ${error.message}`;
      $('#sonic-build-plain').disabled = false;
      $('#sonic-build-symmetric').disabled = false;
    }
  }
  $('#sonic-build-plain').addEventListener('click', () => buildSonic(false));
  $('#sonic-build-symmetric').addEventListener('click', () => buildSonic(true));

  $('#sonic-family-filter').addEventListener('change', renderSonicTable);
  $('#sonic-search').addEventListener('input', renderSonicTable);
  $('#oracle-report-open').addEventListener('click', () => openArtifact(artifact('perception', 'oracle_human_report')));
  $('#sonic-viewer-open').addEventListener('click', async () => {
    const geometry = artifact('perception', 'system_geometry');
    try {
      await post('/api/pipeline', { action: 'open_sonic_viewer', artifact_id: geometry?.artifact_id || '' });
      toast(text('viewerOpened'));
    } catch (error) { toast(error.message); }
  });

  $('#qm-program').addEventListener('change', updateQmChoices);
  $('#qm-composite-method').addEventListener('change', updateCompositeChoices);
  $('#qm-composite-implementation').addEventListener('change', updateCompositeChoices);
  $('#qm-optimizer').addEventListener('change', updateQmChoices);
  $('#qm-initial-hessian-mode').addEventListener('change', updateQmChoices);
  $('#qm-hessian').addEventListener('change', () => {
    $('#qm-hessian-options').classList.toggle('hidden', !$('#qm-hessian').checked);
    updateHessianBasisChoices();
  });
  $('#qm-hessian-basis').addEventListener('change', updateHessianBasisChoices);
  function updateHessianBasisChoices() {
    const enabled = $('#qm-hessian').checked;
    const modal = enabled && $('#qm-hessian-basis').value === 'normal-modes';
    $('#qm-hessian-options').classList.toggle('hidden', !enabled);
    $('#qm-normal-mode-source-row').classList.toggle('hidden', !modal);
    $('#qm-normal-mode-step-row').classList.toggle('hidden', !modal);
    $('#qm-normal-mode-generate-row').classList.toggle('hidden', !modal);
    $('#qm-normal-mode-reference-row').classList.toggle('hidden', !modal || !$('#qm-normal-mode-generate').checked);
  }
  $('#qm-normal-mode-generate').addEventListener('change', updateHessianBasisChoices);
  function updateStationaryPointChoices() {
    const transitionState = $('#qm-stationary-point').value === 'transition_state';
    if (transitionState) {
      $('#qm-coordinate-scope').value = 'full';
      $('#qm-hessian').checked = true;
    }
    $('#qm-hessian').disabled = transitionState;
    updateHessianBasisChoices();
  }
  $('#qm-stationary-point').addEventListener('change', updateStationaryPointChoices);
  updateStationaryPointChoices();
  $('#qm-prepare').addEventListener('click', async () => {
    try {
      const targetOption = $('#qm-machine').selectedOptions[0];
      const targetKind = targetOption?.dataset.kind || $('#qm-machine').value;
      const execution = targetKind === 'local' ? 'local' : targetKind === 'remote' ? 'remote' : 'auto';
      const preferredTargets = targetKind === 'remote' ? [$('#qm-machine').value] : [];
      const qmProgram = $('#qm-program').value;
      await pipeline({ action: 'prepare', menu: 'exploitation', options: { stationary_point: $('#qm-stationary-point').value, composite_method: $('#qm-composite-method').value, composite_implementation: $('#qm-composite-implementation').value, method: qmProgram === 'nwchem' ? $('#nwchem-method').value : $('#qm-method').value, basis: qmProgram === 'nwchem' ? $('#nwchem-basis').value : '', program: qmProgram, qm_program: qmProgram, optimizer: $('#qm-optimizer').value, initial_hessian_mode: $('#qm-initial-hessian-mode').value, initial_hessian_backend: $('#qm-initial-hessian-backend').value, initial_hessian_method: $('#qm-initial-hessian-method').value, initial_hessian_basis: $('#qm-initial-hessian-basis').value, initial_hessian_route: $('#qm-initial-hessian-route').value, initial_hessian_engine: $('#qm-initial-hessian-engine').value, initial_hessian_file: $('#qm-initial-hessian-file').value, initial_hessian_kind: $('#qm-initial-hessian-kind').value, xtb_model: $('#xtb-model').value, gdv_coordinates: $('#gdv-coordinates').value, coordinate_system: 'SONIC', coordinate_scope: $('#qm-coordinate-scope').value, electronic_state: Number($('#qm-state').value), excited_states: Number($('#qm-roots').value), state_spin: $('#qm-spin').value, freeze_core: $('#qm-freeze-core').checked, gradient_mode: $('#qm-gradient').value, numerical_gradient_step_bohr: Number($('#qm-gradient-step').value), numerical_gradient_stencil: $('#qm-gradient-stencil').value, backend_threads: Number($('#qm-backend-threads').value), fd_parallel_workers: Number($('#qm-fd-workers').value), execution, preferred_targets: preferredTargets, execution_target: $('#qm-machine').value, launch_machine: $('#qm-machine').value, cpu_cores: Number($('#qm-cpu').value), memory_gb: Number($('#qm-memory').value), hessian: $('#qm-hessian').checked, request_hessian: $('#qm-hessian').checked, hessian_displacement_basis: $('#qm-hessian-basis').value, normal_mode_source: $('#qm-normal-mode-source').value, normal_mode_step_sqrt_amu_bohr: Number($('#qm-normal-mode-step').value), generate_normal_modes_first: $('#qm-normal-mode-generate').checked, normal_mode_reference_program: $('#qm-normal-mode-reference-program').value, normal_mode_reference_method: $('#qm-normal-mode-reference-method').value, normal_mode_reference_basis: $('#qm-normal-mode-reference-basis').value } });
      $('#qm-status').textContent = localizedMessage(menuState('exploitation').message);
    } catch (error) { $('#qm-status').textContent = `Error: ${error.message}`; }
  });
  $('#qm-launch').addEventListener('click', async () => {
    try { await launchAuthorizedBackground('exploitation'); $('#qm-status').textContent = localizedMessage(menuState('exploitation').message); pollExploitation(); }
    catch (error) { $('#qm-status').textContent = `Error: ${error.message}`; }
  });
  async function controlQmJob(control) {
    try { await pipeline({ action: 'job_control', menu: 'exploitation', control }); pollExploitation(); }
    catch (error) { $('#qm-status').textContent = `Error: ${error.message}`; }
  }
  $('#qm-pause').addEventListener('click', () => controlQmJob('pause'));
  $('#qm-resume').addEventListener('click', () => controlQmJob('resume'));
  $('#qm-cancel').addEventListener('click', () => controlQmJob('cancel'));
  $('#qm-restart').addEventListener('click', () => controlQmJob('restart'));
  $('#qm-open-input').addEventListener('click', () => {
    const input = artifact('exploitation', 'qm_input');
    if (input) openArtifact(input);
    else toast(locale === 'it' ? 'Prepara prima l’input QM.' : 'Prepare the QM input first.');
  });
  $('#qm-open-output').addEventListener('click', () => {
    const output = artifact('exploitation', 'qm_output');
    if (output) openArtifact(output);
    else toast(locale === 'it' ? 'Nessun output disponibile.' : 'No output available.');
  });
  $('#hessian-analysis-open').addEventListener('click', async () => {
    const dialog = $('#hessian-dialog');
    $('#hessian-analysis-content').classList.add('hidden');
    $('#hessian-analysis-status').textContent = locale === 'it' ? 'Analisi MATRIX in corso…' : 'Running MATRIX analysis…';
    dialog.showModal();
    try {
      const response = await post('/api/pipeline', { action: 'hessian_analysis', menu: 'exploitation' });
      state = response;
      renderHessianAnalysis(response.pipeline?.hessian_analysis || response.hessian_analysis);
    } catch (error) { $('#hessian-analysis-status').textContent = `Error: ${error.message}`; }
  });
  $('#hessian-close').addEventListener('click', () => $('#hessian-dialog').close());
  $('#ped-threshold').addEventListener('input', renderPed);
  $('#normal-modes-open').addEventListener('click', async () => {
    try { await post('/api/pipeline', { action: 'open_normal_modes' }); }
    catch (error) { toast(error.message); }
  });

  $$('[data-continue]').forEach((button) => button.addEventListener('click', () => {
    const index = stages.indexOf(stage);
    if (stage === 'perception') openStage('path');
    else if (index >= 0 && index < stages.length - 1) openStage(stages[index + 1]);
  }));
  $$('[data-back]').forEach((button) => button.addEventListener('click', () => {
    if (stage !== 'input' && window.history.length > 1) { window.history.back(); return; }
    if (stage === 'input') { $('#workflow-screen').classList.add('hidden'); $('#problem-screen').classList.remove('hidden'); }
  }));
  $$('.km-choice[data-path]').forEach((button) => button.addEventListener('click', () => {
    selectedPath = button.dataset.path;
    openStage(selectedPath === 'flexible' ? 'exploration' : 'exploitation');
  }));

  function explorationAssignments() {
    return $$('[data-exploration-class]').map((select) => ({
      label: select.dataset.explorationClass,
      classification: select.value,
      rationale: 'KEYMAKER guided exploration classification'
    }));
  }

  $('#exploration-classify').addEventListener('click', async () => {
    try {
      state = await post('/api/pipeline', { action: 'classify_sonic', assignments: explorationAssignments() });
      renderExploration();
    } catch (error) { $('#exploration-plan-status').textContent = error.message; }
  });

  $('#exploration-configure').addEventListener('click', async () => {
    const hard = $$('[data-exploration-class]').filter((select) => select.value === 'hard').map((select) => {
      const label = select.dataset.explorationClass;
      const values = ($(`[data-exploration-values="${CSS.escape(label)}"]`)?.value || '').split(',').map((value) => Number(value.trim())).filter(Number.isFinite);
      return { label, values };
    });
    const soft = $$('[data-exploration-class]').filter((select) => select.value === 'soft').map((select) => ({ label: select.dataset.explorationClass }));
    try {
      state = await post('/api/pipeline', { action: 'configure_exploration', soft_coordinates: soft, hard_coordinates: hard, ga_options: { objective_count: 2 } });
      renderExploration();
    } catch (error) { $('#exploration-plan-status').textContent = error.message; }
  });

  $('#exploration-launch').addEventListener('click', async () => {
    try {
      state = await post('/api/pipeline', { action: 'prepare', menu: 'exploration', options: { sampler: 'GENETIC_ALGORITHM', owner: 'KEYMAKER -> SENTINEL', exploration_plan: state.presentation.exploration_plan } });
      state = await launchAuthorizedBackground('exploration');
      $('#exploration-plan-status').textContent = locale === 'it' ? 'GA separati lanciati; attesa degli archivi per CYPHER.' : 'Separate GAs launched; waiting for archives for CYPHER.';
    } catch (error) { $('#exploration-plan-status').textContent = error.message; }
  });

  $('#exploration-analyze').addEventListener('click', async () => {
    const archive = artifact('exploration', 'ensemble') || artifact('exploration', 'exploration_archive');
    if (!archive) return;
    try {
      explorationAnalysis = await post('/api/exploration/analyze', { path: archive.path, maximum_representatives: 32 });
      renderMedoidGallery();
      $('#exploration-plan-status').textContent = locale === 'it'
        ? `CYPHER ha prodotto ${explorationAnalysis.cluster_count} medoidi prima di L0.`
        : `CYPHER produced ${explorationAnalysis.cluster_count} medoids before L0.`;
    } catch (error) { $('#exploration-plan-status').textContent = error.message; }
  });

  (async () => {
    try {
      // Do not let a browser-reused DOM image survive a fresh KEYMAKER page.
      $('#molecule-preview').classList.add('hidden');
      $('#preview-image').removeAttribute('src');
      $('#preview-text').textContent = '';
      $('#show-3d').classList.add('hidden');
      state = await (await fetch('/api/bootstrap')).json();
      executionTargets = state.system?.execution_targets || [];
      configureExecutionTargets();
      configureQmBackends();
      sessionToken = state.session_token || '';
      if (requestedView && stages.includes(requestedView)) {
        $('#problem-screen').classList.add('hidden');
        $('#workflow-screen').classList.remove('hidden');
        showStage(requestedView);
      }
      refresh();
      if (stage === 'exploitation' && ['queued', 'running'].includes(menuState('exploitation').status)) pollExploitation();
    } catch (_) { toast('KEYMAKER server unavailable'); }
    translate();
  })();
})();
