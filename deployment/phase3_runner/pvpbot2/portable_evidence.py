from .full_tactics import *

class FullTactics(FullTactics):
    def verify_evidence(self):
        if self.evidence_verified:return
        if self.config.get('resource_clock_hiatus_scope'):
            from .resource_clock_scope import EVIDENCE,SHA256
            if (self.config['resource_clock_hiatus_scope']!={'evidence':EVIDENCE,'sha256':SHA256}
                    or self.config['evidence_sha256'].get(EVIDENCE)!=SHA256):
                raise ValueError('resource clock scope requires its exact observed evidence')
        if not self.config.get('evidence_sha256'):
            raise ValueError('live full tactics need recorded mechanical evidence')
        if self.guard_body20111_enabled:
            if any(self.config['evidence_sha256'].get(path) != sha
                   for path,sha in GUARD_BODY20111_EVIDENCE.items()):
                raise ValueError('body20111 Guard reset requires bound 015 execution and 011 source evidence')
        if self.guard_walk_reset_enabled:
            if any(self.config['evidence_sha256'].get(path) != sha
                   for path,sha in GUARD_WALK_RESET_EVIDENCE.items()):
                raise ValueError('Guard walk reset requires bound 004/015/042/058 actual execution evidence')
        if self.config.get('guard_clock_hiatus_scope'):
            from .guard_lifecycle_scope import EVIDENCE, EVIDENCE_SHA256
            scope = self.config['guard_clock_hiatus_scope']
            if (scope.get('evidence') != EVIDENCE or scope.get('sha256') != EVIDENCE_SHA256
                    or self.config['evidence_sha256'].get(EVIDENCE) != EVIDENCE_SHA256):
                raise ValueError('Guard lifecycle scope evidence is not bound to this configuration')
        if self.config.get('heavy_charge_clock_hiatus_scope'):
            from .heavy_charge_clock_scope import EVIDENCE, EVIDENCE_SHA256
            scope = self.config['heavy_charge_clock_hiatus_scope']
            if (scope.get('evidence') != EVIDENCE or scope.get('sha256') != EVIDENCE_SHA256
                    or self.config['evidence_sha256'].get(EVIDENCE) != EVIDENCE_SHA256):
                raise ValueError('Heavy charge lifecycle evidence is not bound to this configuration')
        if self.config.get('full_skill_clock_hiatus_scope'):
            from .full_skill_clock_scope import (EVIDENCE, EVIDENCE_SHA256,
                FRAME_MANIFEST, FRAME_MANIFEST_SHA256)
            scope = self.config['full_skill_clock_hiatus_scope']
            if (scope.get('evidence') != EVIDENCE or scope.get('sha256') != EVIDENCE_SHA256
                    or scope.get('frame_manifest') != FRAME_MANIFEST
                    or scope.get('frame_manifest_sha256') != FRAME_MANIFEST_SHA256
                    or self.config['evidence_sha256'].get(EVIDENCE) != EVIDENCE_SHA256
                    or self.config['evidence_sha256'].get(FRAME_MANIFEST) != FRAME_MANIFEST_SHA256):
                raise ValueError('full Skill lifecycle scope evidence is not bound to this configuration')
        # The distribution pins the calibrated summary instead of the private replays.
        from portable_binding import proof
        if self.config['evidence_sha256'] != proof.get()['evidence']:
            raise ValueError('full tactic evidence identity mismatch')
        self.evidence_verified = True
