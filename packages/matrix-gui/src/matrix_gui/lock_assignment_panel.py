"""LOCK Studio review of candidate identities, raw profiles and QM shifts."""
from __future__ import annotations

import json
from pathlib import Path
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLineEdit,
    QPushButton,QComboBox,QTableWidget,QTableWidgetItem,QLabel,QFileDialog,QMessageBox,QSplitter)
from PySide6.QtCore import Qt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from .atomic_io import atomic_json_write


class LockAssignmentPanel(QWidget):
    def __init__(self,state,submit,parent=None):
        super().__init__(parent);self.state=state;self.submit=submit;self.review=None
        layout=QVBoxLayout(self);form=QFormLayout()
        self.source=QLineEdit();self.config=QLineEdit();self.surface=QLineEdit();self.profile=QLineEdit()
        for title,field in [('Assignment result',self.source),('Workflow configuration',self.config),
                            ('Native surface',self.surface),('Profile result (optional)',self.profile)]:
            row=QHBoxLayout();row.addWidget(field);button=QPushButton('Choose…')
            button.clicked.connect(lambda checked=False,f=field:self._choose(f));row.addWidget(button);form.addRow(title,row)
        layout.addLayout(form)
        buttons=QHBoxLayout();load=QPushButton('Load result / review');load.clicked.connect(self.load)
        self.run_mode=QComboBox();self.run_mode.addItems(['Assignments and alternatives','Sampled-profile fit'])
        run=QPushButton('Run configuration');run.clicked.connect(self.run)
        buttons.addWidget(load);buttons.addWidget(self.run_mode);buttons.addWidget(run);layout.addLayout(buttons)
        self.summary=QLabel('Load an assignment result to inspect candidate identities.');self.summary.setWordWrap(True);layout.addWidget(self.summary)
        self.figure=Figure(figsize=(7,4),tight_layout=True);self.canvas=FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(230)
        layout.addWidget(NavigationToolbar2QT(self.canvas,self));layout.addWidget(self.canvas,1)
        split=QSplitter(Qt.Horizontal)
        self.peaks=QTableWidget(0,5);self.peaks.setHorizontalHeaderLabels(['Peak ID','Observed / MHz','Status','Calculated / MHz','Residual / MHz'])
        self.peaks.setSelectionBehavior(QTableWidget.SelectRows);self.peaks.setEditTriggers(QTableWidget.NoEditTriggers)
        self.peaks.itemSelectionChanged.connect(self.select_peak);split.addWidget(self.peaks)
        self.candidates=QTableWidget(0,4);self.candidates.setHorizontalHeaderLabels(['Catalogue ID','Prediction / MHz','Δ matching cost','Blend components'])
        self.candidates.setSelectionBehavior(QTableWidget.SelectRows);self.candidates.setEditTriggers(QTableWidget.NoEditTriggers);split.addWidget(self.candidates)
        layout.addWidget(split,1)
        self.parameters=QTableWidget(0,5);self.parameters.setHorizontalHeaderLabels(['Parameter','Initial','QM predicate','Fitted','Marginal shift / σ'])
        self.parameters.setEditTriggers(QTableWidget.NoEditTriggers);layout.addWidget(self.parameters)
        self.hypotheses=QTableWidget(0,3);self.hypotheses.setHorizontalHeaderLabels(['Assignment hypothesis','Status','Penalized χ²'])
        self.hypotheses.setEditTriggers(QTableWidget.NoEditTriggers);layout.addWidget(self.hypotheses)
        decision=QHBoxLayout();self.reason=QLineEdit();self.reason.setPlaceholderText('Reason for assignment decision (required)')
        choose=QPushButton('Choose candidate');choose.clicked.connect(self.choose_candidate)
        reject=QPushButton('Leave unassigned');reject.clicked.connect(lambda:self.decide(None))
        save=QPushButton('Save review and export');save.clicked.connect(self.save)
        decision.addWidget(self.reason,1);decision.addWidget(choose);decision.addWidget(reject);decision.addWidget(save);layout.addLayout(decision)
        self.notes=QLabel('Decisions are saved with source and event hashes. They remain proposals for normal fit qualification.');self.notes.setWordWrap(True);layout.addWidget(self.notes)

    def _choose(self,field):
        value,_=QFileDialog.getOpenFileName(self,'Select LOCK artifact',field.text(),'LOCK artifacts (*.json *.npz);;All files (*)')
        if value:field.setText(value)

    def load(self):
        try:
            from matrix_rovib import build_assignment_review
            result=json.loads(Path(self.source.text()).expanduser().read_text())
            config=json.loads(Path(self.config.text()).expanduser().read_text()) if self.config.text().strip() else None
            profile=json.loads(Path(self.profile.text()).expanduser().read_text()) if self.profile.text().strip() else None
            if result.get('schema')=='matrix.lock.assignment_review.v1':
                from matrix_rovib.assignment_checkpoint import assignment_fingerprint
                payload={k:v for k,v in result.items() if k!='review_sha256'}
                if assignment_fingerprint(payload)!=result.get('review_sha256'):raise ValueError('review content hash mismatch')
                self.review=result
            else:self.review=build_assignment_review(result,configuration=config,profile_result=profile)
            self.refresh()
        except (OSError,ValueError,KeyError,ImportError) as exc:QMessageBox.critical(self,'LOCK assignment review',str(exc))

    @staticmethod
    def fill(table,rows):
        table.setRowCount(len(rows))
        for i,values in enumerate(rows):
            for j,v in enumerate(values):table.setItem(i,j,QTableWidgetItem('' if v is None else str(v)))
        table.resizeColumnsToContents()

    def refresh(self):
        r=self.review
        self.fill(self.peaks,[(x['peak']['id'],x['peak']['frequency_MHz'],
            'reviewed: '+str(r['decisions'][str(x['peak']['id'])]) if str(x['peak']['id']) in r['decisions'] else x['status'],
            x['calculated_MHz'],x['residual_MHz']) for x in r['rows']])
        self.fill(self.parameters,[(p['path'],p['initial'],p['qm_value'],p['fitted'],p['marginal_shift_over_sigma']) for p in r['parameters']])
        alt=r.get('alternatives') or {}
        self.fill(self.hypotheses,[(h['identity'][:12],h['status'],h['objective']) for h in alt.get('hypotheses',[])])
        self.summary.setText(f"{len(r['rows'])} peaks; {len(r['events'])} review decisions. "
            f"Alternatives: {alt.get('status','not compared')}. QM shifts below are marginal diagnostics.")
        self.plot()
        if self.peaks.rowCount():self.peaks.selectRow(0)

    def plot(self):
        self.figure.clear();top,bottom=self.figure.subplots(2,1,sharex=True)
        r=self.review;profile=r.get('profile')
        if profile:
            channels=profile['channels'];x=[c['frequency_MHz'] for c in channels]
            top.plot(x,[c['signal'] for c in channels],label='Observed',color='#234d70')
            top.plot(x,[c['calculated'] for c in channels],label='Calculated',color='#b65822')
            bottom.plot(x,[c['residual'] for c in channels],color='#234d70');bottom.set_ylabel('Signal residual')
        else:
            rows=r['rows'];x=[p['peak']['frequency_MHz'] for p in rows]
            top.vlines(x,0,1,color='#234d70',label='Observed')
            catalogue=r['catalogue'];maximum=max((c.get('relative_intensity',1.) for c in catalogue),default=1.)
            top.vlines([c['frequency_MHz'] for c in catalogue],0,[-c.get('relative_intensity',1.)/maximum for c in catalogue],color='#b65822',label='Initial catalogue')
            valid=[p for p in rows if p['residual_MHz'] is not None]
            bottom.scatter([p['peak']['frequency_MHz'] for p in valid],[p['residual_MHz'] for p in valid],s=12)
            bottom.set_ylabel('C−O / MHz')
        if self.peaks.currentRow()>=0 and self.peaks.currentRow()<len(r['rows']):
            top.axvline(r['rows'][self.peaks.currentRow()]['peak']['frequency_MHz'],color='#478871',alpha=.5)
        top.set_ylabel('Signal / sticks');top.legend(loc='upper right');bottom.axhline(0,color='gray',lw=.6)
        bottom.set_xlabel('Frequency / MHz');self.canvas.draw_idle()

    def select_peak(self):
        if self.review is None:return
        i=self.peaks.currentRow()
        if i<0:return
        row=self.review['rows'][i];lookup={str(c['id']):c for c in self.review['catalogue']}
        candidates=[]
        for c in row['candidates']:
            cid=c.get('catalogue_id');line=lookup.get(str(cid),{})
            candidates.append((cid,line.get('frequency_MHz'),c.get('global_cost_increase'),len(line.get('components',[]))))
        self.fill(self.candidates,candidates);self.plot()

    def choose_candidate(self):
        i=self.candidates.currentRow()
        if i<0:return
        value=self.candidates.item(i,0).text();self.decide(value or None)

    def decide(self,cid):
        if self.review is None or self.peaks.currentRow()<0:return
        try:
            from matrix_rovib import record_assignment_decision
            peak=self.review['rows'][self.peaks.currentRow()]['peak']['id']
            self.review=record_assignment_decision(self.review,peak_id=peak,catalogue_id=cid,reason=self.reason.text())
            self.reason.clear();self.refresh()
        except ValueError as exc:QMessageBox.warning(self,'LOCK decision',str(exc))

    def save(self):
        if self.review is None:return
        filename,_=QFileDialog.getSaveFileName(self,'Save reproducible assignment review',str(self.state.workspace.reports/'lock_assignment_review.json'),'JSON (*.json)')
        if not filename:return
        try:
            from matrix_rovib import reviewed_assignment_report
            export=reviewed_assignment_report(self.review);path=atomic_json_write(filename,self.review)
            atomic_json_write(path.with_name(path.stem+'_assignments.json'),export)
            self.notes.setText(f'Saved {path}; exported proposals require normal qualification.')
        except (OSError,ValueError) as exc:QMessageBox.critical(self,'LOCK review export',str(exc))

    def run(self):
        try:
            from .actions import lock_assignment_workflow_action
            mode='assign' if self.run_mode.currentIndex()==0 else 'profile-fit'
            output=self.source.text() if mode=='assign' else self.profile.text()
            action=lock_assignment_workflow_action(self.state,configuration=self.config.text(),
                surface=self.surface.text(),output=output,mode=mode)
            self.submit(action)
        except (ValueError,OSError) as exc:QMessageBox.critical(self,'LOCK workflow',str(exc))
