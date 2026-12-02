from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import json
import time
import zipfile

import numpy as np
import pytest

from liver_tumor.dicom_external import GeometryError, ct_geometry, segment_mapping, verify_seg_geometry
from liver_tumor.external import (CALIBRATION_ID, COLLECTION, dataset_fingerprint, evaluate_external,
    metadata_pair, prepare_external, resolve_candidate, select_cohort, validate_candidate)
from liver_tumor.utils import json_read, json_write, object_hash, sha256_file


def header(z):
    return NS(Modality="CT", Rows=16, Columns=20, NumberOfFrames=1,
        PatientID="CRLM-fixture", SeriesInstanceUID="1.2.3", StudyInstanceUID="1.2",
        FrameOfReferenceUID="1.3", SOPInstanceUID=f"1.2.3.{z + 1}",
        ImageOrientationPatient=[1, 0, 0, 0, 1, 0], PixelSpacing=[2, 3],
        ImagePositionPatient=[10, 20, 2 * z])


def test_ct_sorts_by_physical_position_and_maps_row_column_spacing_to_ras():
    headers = [header(z) for z in (2, 0, 1)]
    order, affine = ct_geometry(headers)
    assert order == [1, 2, 0]
    np.testing.assert_allclose(affine, [[-3,0,0,-10],[0,-2,0,-20],[0,0,2,0],[0,0,0,1]])


@pytest.mark.parametrize("failure", ["duplicate", "gap", "tilt", "mixed"])
def test_ct_refuses_unsafe_geometries_before_prediction(failure):
    headers = [header(z) for z in range(3)]
    if failure == "duplicate": headers[2].ImagePositionPatient[2] = 2
    if failure == "gap": headers[2].ImagePositionPatient[2] = 6
    if failure == "tilt": headers[2].ImagePositionPatient[0] += .5
    if failure == "mixed": headers[2].SeriesInstanceUID = "another"
    with pytest.raises(GeometryError): ct_geometry(headers)


def seg_fixture(headers):
    frames=[]
    for ds in reversed(headers):
        frames.append(NS(DerivationImageSequence=[NS(SourceImageSequence=[NS(ReferencedSOPInstanceUID=ds.SOPInstanceUID)])],
            PlanePositionSequence=[NS(ImagePositionPatient=ds.ImagePositionPatient.copy())],
            SegmentIdentificationSequence=[NS(ReferencedSegmentNumber=1)]))
    return NS(PatientID=headers[0].PatientID, StudyInstanceUID=headers[0].StudyInstanceUID,
        FrameOfReferenceUID=headers[0].FrameOfReferenceUID, Rows=16, Columns=20,
        SegmentationType="BINARY", NumberOfFrames=len(frames), PerFrameFunctionalGroupsSequence=frames,
        SharedFunctionalGroupsSequence=[NS(PlaneOrientationSequence=[NS(ImageOrientationPatient=[1,0,0,0,1,0])],
            PixelMeasuresSequence=[NS(PixelSpacing=[2,3])])])


def test_seg_frame_references_and_positions_are_both_required():
    headers=[header(z) for z in range(3)]
    seg=seg_fixture(headers)
    assert verify_seg_geometry(seg,headers)["spatial_correspondence_independently_verified"]
    seg.PerFrameFunctionalGroupsSequence[0].PlanePositionSequence[0].ImagePositionPatient[2] += .1
    with pytest.raises(GeometryError,match="positions differ"): verify_seg_geometry(seg,headers)


def test_mapping_excludes_future_liver_remnant_and_requires_expert_tumor_labels():
    descriptions=[NS(SegmentNumber=i+1,SegmentLabel=name) for i,name in enumerate(("Liver","Liver_Remnant","Portal","Tumor_1","Tumor_2"))]
    liver,tumors,_=segment_mapping(descriptions)
    assert liver==1 and tumors==[4,5]
    with pytest.raises(GeometryError,match="at least one Tumor"):
        segment_mapping(descriptions[:3])


def test_segment_metadata_hash_survives_json_with_double_digit_numbers():
    descriptions=[NS(SegmentNumber=1,SegmentLabel="Liver")]
    descriptions.extend(NS(SegmentNumber=i,SegmentLabel=f"Tumor_{i}") for i in range(2,13))
    liver,tumors,labels=segment_mapping(descriptions)
    assert liver==1 and tumors==list(range(2,13))
    record={"dicom_provenance":{"segment_labels":labels}}
    assert "10" in labels
    assert object_hash(record)==object_hash(json.loads(json.dumps(record)))


def records(n=12):
    return [{"collection_id":COLLECTION,"analysis_result_id":None,"PatientID":f"CRLM-{i}",
        "StudyInstanceUID":f"1.{i}","SeriesInstanceUID":f"1.{i}.{modality}","Modality":modality,
        "instanceCount":3 if modality=="CT" else 1,"license_short_name":"CC BY 4.0"}
        for i in range(n) for modality in ("CT","SEG")]


def test_cohort_is_order_independent_and_rejects_automatic_analysis_annotations():
    a=select_cohort(records(),5,"v25")
    b=select_cohort(list(reversed(records())),5,"v25")
    assert a==b and a["minimum_eligible"]==4 and not a["replacements_allowed"]
    assert len({c["patient_id"] for c in a["selected"]})==5
    bad=records()
    bad[0]["analysis_result_id"]="automatic segmentation"
    with pytest.raises(ValueError,match="expert annotations"): select_cohort(bad,5)
    patient=deepcopy(a["selected"][0])
    patient["series"].append(patient["series"][0])
    with pytest.raises(GeometryError,match="unambiguous"): metadata_pair(patient)


def test_exact_image_fingerprint_is_independent_of_numpy_memory_order():
    a=np.arange(120,dtype=np.float32).reshape(4,5,6)
    assert dataset_fingerprint(a)==dataset_fingerprint(np.asfortranarray(a))
    assert dataset_fingerprint(a)!=dataset_fingerprint(a+1)


@pytest.mark.parametrize("nested", [False,True])
def test_external_candidate_accepts_full_or_compact_selected_zip(tmp_path,nested):
    archive=tmp_path/'candidate.zip'
    prefix='liver_roi_v2_fp/'
    model=prefix+('model/' if nested else '')
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr(prefix+'protocol.json','{}')
        z.writestr(model+'best.pt',b'fine')
        z.writestr(model+'stage1.pt',b'coarse')
        z.writestr(model+'inference_config.json','{"calibration_identity":"'+CALIBRATION_ID+'"}')
        z.writestr(prefix+'unrelated.py',b'must not extract')
    result=resolve_candidate(archive,extraction_root=tmp_path/'scratch')
    assert (result/'best.pt').read_bytes()==b'fine'
    assert (result/'stage1.pt').read_bytes()==b'coarse'
    assert not (result/'unrelated.py').exists()


def test_frozen_candidate_rejects_post_selection_threshold_change(tmp_path,monkeypatch):
    import liver_tumor.external as module
    (tmp_path/'best.pt').write_bytes(b'fine')
    (tmp_path/'stage1.pt').write_bytes(b'coarse')
    fine,coarse=sha256_file(tmp_path/'best.pt'),sha256_file(tmp_path/'stage1.pt')
    monkeypatch.setattr(module,'EXPECTED_MODEL',fine)
    monkeypatch.setattr(module,'EXPECTED_LOCATOR',coarse)
    monkeypatch.setattr(module,'calibration_implementation',lambda:module.CALIBRATION_CODE)
    frozen={'checkpoint_sha256':fine,'coarse_sha256':coarse,'calibration_identity':CALIBRATION_ID,
        'tumor_threshold':.5,'component_seed_threshold':.9,'tta':False,'min_tumor_mm3':0}
    config={'checkpoint_sha256':fine,**{k:frozen[k] for k in ('calibration_identity','tumor_threshold','component_seed_threshold','tta','min_tumor_mm3')}}
    json_write(tmp_path/'inference_config.json',config)
    validate_candidate(tmp_path,frozen)
    config['component_seed_threshold']=.8
    json_write(tmp_path/'inference_config.json',config)
    with pytest.raises(ValueError,match='Changed frozen'): validate_candidate(tmp_path,frozen)


@pytest.mark.parametrize('conflict',[None,'locator','settings'])
@pytest.mark.parametrize('zipped',[False,True])
def test_auto_input_accepts_identical_copies_and_refuses_real_differences(tmp_path,conflict,zipped):
    for index in range(2):
        model=tmp_path/f'copy_{index}'/'model'
        model.mkdir(parents=True)
        (model/'best.pt').write_bytes(b'identical fine weights')
        (model/'stage1.pt').write_bytes(b'different locator' if conflict=='locator' and index else b'identical locator')
        json_write(model/'inference_config.json',{'checkpoint_sha256':sha256_file(model/'best.pt'),
            'calibration_identity':CALIBRATION_ID,'tumor_threshold':.5,
            'component_seed_threshold':.8 if conflict=='settings' and index else .9,
            'tta':False,'min_tumor_mm3':0,'status':f'nonpredictive status text {index}'})
        if zipped:
            with zipfile.ZipFile(tmp_path/f'copy_{index}.zip','w') as archive:
                archive.writestr('candidate/protocol.json','{}')
                for name in ('best.pt','stage1.pt','inference_config.json'):
                    archive.write(model/name,'candidate/'+name)
    search=tmp_path
    if zipped:
        search=tmp_path/'archives'
        search.mkdir()
        for archive in tmp_path.glob('*.zip'):archive.rename(search/archive.name)
    if conflict:
        with pytest.raises(ValueError,match='Multiple different frozen candidates'):
            resolve_candidate(search_root=search,extraction_root=tmp_path/'scratch')
    else:
        selected=resolve_candidate(search_root=search,extraction_root=tmp_path/'scratch')
        assert (selected/'best.pt').read_bytes()==b'identical fine weights'
        assert (selected/'stage1.pt').read_bytes()==b'identical locator'
        if not zipped:assert selected==tmp_path/'copy_0/model'


def test_transport_failures_do_not_become_patient_exclusions(tmp_path):
    class Client:
        def get_series_size(self,_):return 1
        def download_from_selection(self,**_):raise OSError('network down')
    cohort=select_cohort(records(),2,'v25')
    with pytest.raises(OSError,match='network down'):
        prepare_external(Client(),cohort,tmp_path/'raw',tmp_path/'cache',tmp_path/'output',set(),time.monotonic()+60)


def test_external_resume_imports_only_saved_artifacts_with_matching_source(tmp_path):
    from liver_tumor.external import restore_output
    archive=tmp_path/'previous_external.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('external/cohort_pre_pixel_lock.json','{}')
        z.writestr('external/source_identity.json','{"external_source_sha256":"same-source"}')
        z.writestr('external/candidate/cases/patient.json','{}')
        z.writestr('external/unrelated.py','must not extract')
    output=tmp_path/'output'
    assert restore_output(archive,output,'same-source',extraction_root=tmp_path/'scratch')
    assert (output/'candidate/cases/patient.json').is_file()
    assert not (output/'unrelated.py').exists()
    with pytest.raises(ValueError,match='source differs'):
        restore_output(archive,tmp_path/'bad','changed-source',extraction_root=tmp_path/'scratch')


def test_external_scoring_locks_before_predicting_and_resumes_fixed_arms(tmp_path,monkeypatch):
    """Synthetic control-plane test only; fake exports/scores are not medical evidence."""
    import liver_tumor.external as module
    output,scratch,model=(tmp_path/n for n in ('output','scratch','model'))
    output.mkdir();model.mkdir()
    (model/'stage1.pt').write_bytes(b'coarse')
    (model/'best.pt').write_bytes(b'fine')
    monkeypatch.setattr(module,'EXPECTED_LOCATOR',sha256_file(model/'stage1.pt'))
    monkeypatch.setattr(module,'validate_candidate',lambda *_:{})
    image,label=tmp_path/'image.nii.gz',tmp_path/'reference.nii.gz'
    image.write_bytes(b'synthetic CT');label.write_bytes(b'synthetic label')
    true=np.ones((16,16,8),np.uint8);true[3:6,3:6,2:5]=2
    case={'id':'synthetic','image_sha256':sha256_file(image),'label_sha256':sha256_file(label),'spacing':[1,1,2]}
    manifest={'cohort_identity':'toy','cases':[case],'selected_patients':1,'excluded':[]}
    manifest['identity']=object_hash(manifest)
    json_write(output/'runtime_external_paths.json',{'synthetic':{'image':str(image),'label':str(label)}})
    calls=[]
    def predict(checkpoint,image_path,destination,**kwargs):
        assert (output/'external_test_lock.json').is_file()
        arm=Path(destination).parts[-3]
        calls.append(arm)
        pred=true.copy() if arm=='candidate' else np.ones_like(true)
        Path(destination).mkdir(parents=True,exist_ok=True)
        (Path(destination)/'segmentation.nii.gz').write_bytes(pred.tobytes())
        return pred,NS(image=np.zeros(true.shape),spacing=np.array([1,1,2])),{}
    monkeypatch.setattr(module,'predict_file',predict)
    monkeypatch.setattr(module,'load_label',lambda *_:true.copy())
    monkeypatch.setattr(module,'write_diagnostic',lambda *_:None)
    first=evaluate_external(model,{},manifest,output,scratch,device='cpu')
    assert calls==['v1_control','candidate']
    assert first['candidate']['tumor_positive_case_dice']['mean']==1
    assert first['v1_control']['tumor_positive_case_dice']['mean']==0
    assert json_read(output/'progress.json')['status']=='completed'
    again=evaluate_external(model,{},manifest,output,scratch,device='cpu')
    assert len(calls)==2 and again==first
