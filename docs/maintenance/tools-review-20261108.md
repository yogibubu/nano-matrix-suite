# Audit dei 45 script — 8 novembre 2026

Classificazione basata su codice, responsabilità e API richiamate. Non costituisce qualifica scientifica end-to-end.

Il nuovo esecutore passa esplicitamente `backend_workers=4`: i retry precedenti dichiaravano 4 nel report ma ereditavano 16 dal default del driver. Il limite è ora coerente con la dichiarazione.

Due driver di retry sono stati accorpati in un esecutore con preset JSON; restano wrapper per compatibilità. Corretti gli import tra campagne per avvio diretto e come modulo. Nessun file unico è risultato eliminabile sulla sola base del nome o dell'assenza di riferimenti.

Audit Keymaker con verifica implementazioni: 100 protocolli, 99 route, contratti validi, copertura completa, nessun issue. Si tratta di risoluzione delle implementazioni e validazione dei manifest, non di esecuzione dei protocolli.

| File | Decisione | Stato | Motivo |
|---|---|---|---|
| scripts/build_gdv_dyson_export.py | conservare | development | Pipeline Dyson/SPARKS in sviluppo separato. |
| scripts/export_gaussian_ept_batch.py | conservare | development | Pipeline Dyson/SPARKS in sviluppo separato. |
| scripts/export_saved_ept_dyson.py | conservare | development | Pipeline Dyson/SPARKS in sviluppo separato. |
| scripts/extract_vector_plot_points.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/fit_gvpt2_rates.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/inspect_gaussian_anharmonic_field.py | conservare | development | Pipeline Dyson/SPARKS in sviluppo separato. |
| scripts/install_keymaker_app.sh | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/launchers/pyscf-python | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/matrix-gdv | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/matrix-psi4 | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/prepare_gaussian_spectrum.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/qualify_apoc_gdv_dyson.py | conservare | development | Pipeline Dyson/SPARKS in sviluppo separato. |
| scripts/qualify_collective_contact.py | conservare | development | Riferimenti numerici indipendenti o ricerca: preservare fuori dalla superficie stabile. |
| scripts/qualify_hdc_pair_composition.py | conservare | development | Riferimenti numerici indipendenti o ricerca: preservare fuori dalla superficie stabile. |
| scripts/remote/oracle/matrix-submit | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/run_frozen_gaussian_batch.py | conservare | development | Pipeline Dyson/SPARKS in sviluppo separato. |
| scripts/solve_quartic_variational.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/validate-gaussian-input | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| scripts/verify_collective_residue_constraints.py | conservare | development | Riferimenti numerici indipendenti o ricerca: preservare fuori dalla superficie stabile. |
| scripts/verify_hdc_collective_transport.py | conservare | development | Riferimenti numerici indipendenti o ricerca: preservare fuori dalla superficie stabile. |
| scripts/verify_hdc_inverse_arrowhead.py | conservare | development | Riferimenti numerici indipendenti o ricerca: preservare fuori dalla superficie stabile. |
| scripts/verify_hdc_projector_continuity.py | conservare | development | Riferimenti numerici indipendenti o ricerca: preservare fuori dalla superficie stabile. |
| scripts/verify_operator_closure_compatibility.py | conservare | development | Riferimenti numerici indipendenti o ricerca: preservare fuori dalla superficie stabile. |
| tools/campaigns/__init__.py | conservare | maintained | Marcatore necessario agli import del package. |
| tools/campaigns/fit_lcb26_xtb_hessian_corpus.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| tools/campaigns/monitor_lcb25_batch.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| tools/campaigns/oracle_run.py | conservare wrapper | compatibility | Delega a tools/matrix_run.py preservando il comando precedente. |
| tools/campaigns/remote_qm_smoke.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| tools/campaigns/resumable_sync.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| tools/campaigns/resume_missing_original_five.py | conservare | campaign-history | Campagna congelata con preset/percorsi storici e dipendenze tra driver. |
| tools/campaigns/run_ci_core_tests.py | conservare | maintained | Gate del workflow CI. |
| tools/campaigns/run_corrected_lite_model_retries.py | accorpare | compatibility | Delega a tools/campaigns/run_model_retries.py preservando il comando precedente. |
| tools/campaigns/run_fundamental_model_retries.py | accorpare | compatibility | Delega a tools/campaigns/run_model_retries.py preservando il comando precedente. |
| tools/campaigns/run_h2o_lite_four.py | conservare | campaign-history | Campagna congelata con preset/percorsi storici e dipendenze tra driver. |
| tools/campaigns/run_l2_lite_db_addition.py | conservare | campaign-history | Campagna congelata con preset/percorsi storici e dipendenze tra driver. |
| tools/campaigns/run_l2_pl2_fl2_benchmark.py | conservare | campaign-history | Campagna congelata con preset/percorsi storici e dipendenze tra driver. |
| tools/campaigns/run_l2fpa_lite_addition.py | conservare | campaign-history | Campagna congelata con preset/percorsi storici e dipendenze tra driver. |
| tools/campaigns/run_lcb25_l0_population.py | conservare | maintained | Adapter LCB25 sopra esecutore LCB26: codice già condiviso. |
| tools/campaigns/run_lcb26_l0_population.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| tools/campaigns/run_lcb26_mp2_harmonic.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| tools/campaigns/run_lcb26_xtb_harmonic.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| tools/campaigns/run_oracle_hbond_training.py | conservare | maintained | Adapter owner o utility distinta: nessuna duplicazione funzionale dimostrata. |
| tools/campaigns/run_pl2f12_deterministic_retries.py | conservare | campaign-history | Campagna congelata con preset/percorsi storici e dipendenze tra driver. |
| tools/campaigns/saccharin_beyond_pmm_accurate_batch.py | conservare | development | Riferimenti numerici indipendenti o ricerca: preservare fuori dalla superficie stabile. |
| tools/campaigns/saccharin_beyond_pmm_certification.py | conservare | development | Clustering e assegnazione dei controlli estratti in matrix-gfn2; parità verificata su MAC-STUDIO. |

Il clustering e l'assegnazione dei controlli saccharin sono ora implementati in
`matrix_gfn2.beyond_pmm`. Il driver conserva la preparazione molecolare e il
callback del proiettore elettronico. La variante ricostruisce l'operatore dopo
ogni split; non sostituisce il clustering owner che lavora su approssimazioni
già calcolate.

Verifica su MAC-STUDIO, identità `Mac-2.homenet.telecomitalia.it`: 12 test
passati, comprendenti regressioni Beyond-PMM esistenti e confronto esatto con
una fixture congelata del codice precedente. Coperti split, limiti di
profondità, descrittori degeneri, rappresentanti e controlli esclusi dal training.
Non è stata rieseguita la traiettoria di produzione saccharin.

Le altre campagne congelate differiscono per attese, nomi dei progetti e
politiche di backend: conservate per riproducibilità. SPARKS resta separato.
