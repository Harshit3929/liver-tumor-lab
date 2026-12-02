"""Actual optional-library CT/SEG conversion smoke; runs in Kaggle preflight."""
from pathlib import Path

import numpy as np
import pytest


def test_real_dicom_seg_source_mapping_and_nifti_hu_roundtrip(tmp_path):
    pydicom=pytest.importorskip('pydicom')
    hd=pytest.importorskip('highdicom')
    nib=pytest.importorskip('nibabel')
    from pydicom.dataset import FileDataset,FileMetaDataset
    from pydicom.uid import CTImageStorage,ExplicitVRLittleEndian,generate_uid
    from pydicom.sr.coding import Code
    from liver_tumor.dicom_external import convert_patient
    from liver_tumor.volume import load_volume,load_label
    study,series,frame,seg_series=[generate_uid() for _ in range(4)]
    images=[];files=[]
    for z in range(4):
        meta=FileMetaDataset();meta.TransferSyntaxUID=ExplicitVRLittleEndian
        ds=FileDataset(None,{},file_meta=meta,preamble=b'\0'*128)
        for key,value in {'SOPClassUID':CTImageStorage,'SOPInstanceUID':generate_uid(),
            'StudyInstanceUID':study,'SeriesInstanceUID':series,'FrameOfReferenceUID':frame,
            'PatientID':'SYNTHETIC-CRLM','PatientName':'Synthetic^Fixture','PatientBirthDate':'20000101',
            'PatientSex':'O','StudyDate':'20200101','StudyTime':'120000','AccessionNumber':'fixture',
            'StudyID':'1','SeriesNumber':1,'InstanceNumber':z+1,'Modality':'CT',
            'ImageType':['ORIGINAL','PRIMARY','AXIAL'],'Rows':16,'Columns':20,
            'ImageOrientationPatient':[1,0,0,0,1,0],'ImagePositionPatient':[10,20,2*z],
            'PixelSpacing':[2,3],'SliceThickness':2,'SamplesPerPixel':1,
            'PhotometricInterpretation':'MONOCHROME2','BitsAllocated':16,'BitsStored':16,
            'HighBit':15,'PixelRepresentation':1,'RescaleSlope':1,'RescaleIntercept':-1000,'RescaleType':'HU'}.items():setattr(ds,key,value)
        ds.PixelData=np.full((16,20),100+z,dtype=np.int16).tobytes()
        path=tmp_path/f'ct_reverse_name_{9-z}.dcm'
        ds.save_as(path,enforce_file_format=True)
        images.append(ds);files.append(path)
    masks=np.zeros((4,16,20,2),np.uint8)
    masks[:,2:14,2:18,0]=1
    masks[1:3,5:8,6:9,1]=1
    descriptions=[hd.seg.SegmentDescription(segment_number=i+1,segment_label=name,
        segmented_property_category=Code('123037004','SCT','Anatomical Structure'),
        segmented_property_type=Code(code,'SCT',meaning),algorithm_type='MANUAL')
        for i,(name,code,meaning) in enumerate((('Liver','10200004','Liver'),('Tumor_1','108369006','Neoplasm')))]
    segmentation=hd.seg.Segmentation(source_images=images,pixel_array=masks,segmentation_type='BINARY',
        segment_descriptions=descriptions,series_instance_uid=seg_series,series_number=2,
        sop_instance_uid=generate_uid(),instance_number=1,manufacturer='Synthetic fixture',
        manufacturer_model_name='Synthetic',software_versions='0.1',device_serial_number='synthetic',
        transfer_syntax_uid=ExplicitVRLittleEndian,omit_empty_frames=True)
    seg_path=tmp_path/'seg.dcm';segmentation.save_as(seg_path,enforce_file_format=True);files.append(seg_path)
    output=tmp_path/'converted'
    expected={'patient_id':'SYNTHETIC-CRLM','ct_series_uid':series,'seg_series_uid':seg_series,
        'study_uid':study,'ct_instances':4,'seg_instances':1}
    record=convert_patient(list(reversed(files)),expected,output)
    native=nib.load(output/'image.nii.gz')
    assert native.shape==(20,16,4) and native.header.get_xyzt_units()[0]=='mm'
    np.testing.assert_allclose(native.affine,[[-3,0,0,-10],[0,-2,0,-20],[0,0,2,0],[0,0,0,1]])
    for z in range(4):assert np.all(native.get_fdata()[:,:,z]==-900+z)
    label=nib.load(output/'reference.nii.gz').get_fdata()
    assert int((label==2).sum())==18
    volume=load_volume(output/'image.nii.gz')
    mapped=load_label(output/'reference.nii.gz',volume)
    assert int((mapped==2).sum())==18
    assert record['geometry_checks']['spatial_correspondence_independently_verified']
